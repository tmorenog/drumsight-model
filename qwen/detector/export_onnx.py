"""Fixed-size vision + adapter export. No language model or token merger."""
import argparse
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from detector import Detector
from features import H, W, load_vision
from predict import DEFAULT


class Frame(nn.Module):
    def __init__(self, base, adapter):
        super().__init__()
        vision = load_vision(base).float()
        vision.config._attn_implementation = "eager"
        grid = torch.tensor([[1, H, W]])
        self.register_buffer("position", vision.fast_pos_embed_interpolate(grid))
        angles = vision.rot_pos_emb(grid).reshape(H*W, -1).repeat(1, 2)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())
        self.register_buffer("lengths", torch.tensor([0, H*W], dtype=torch.int32))
        self.patch = vision.patch_embed
        self.blocks = vision.blocks
        self.detector = Detector()
        self.detector.load_state_dict(load_file(adapter))

    def forward(self, pixels):
        x = self.patch(pixels) + self.position
        for index, block in enumerate(self.blocks):
            x = x + block.attn(block.norm1(x), cu_seqlens=self.lengths,
                               position_embeddings=(self.cos, self.sin))
            mlp = block.mlp
            hidden = mlp.act_fn(mlp.linear_fc1(block.norm2(x)))
            x = x + mlp.linear_fc2(hidden)
            if index == 17:
                mid = x

        def grid(t):
            return t.reshape(1,H//2,W//2,2,2,-1).permute(0,1,3,2,4,5).reshape(1,H,W,-1)

        return self.detector(grid(mid), grid(x), grid(hidden))[0]


def linear(g, x, weight, bias):
    from torch.onnx.symbolic_helper import _is_none
    result = g.op("MatMul", x, g.op("Transpose", weight, perm_i=[1, 0]))
    return result if _is_none(bias) else g.op("Add", result, bias)


def export(base, path, adapter=DEFAULT):
    torch.set_num_threads(3)
    torch.onnx.register_custom_op_symbolic("aten::asinh", lambda g,x: g.op("Asinh",x), 18)
    # Preserve separate MatMul nodes for weight-only quantization.
    torch.onnx.register_custom_op_symbolic("aten::linear", linear, 18)
    with torch.no_grad():
        torch.onnx.export(Frame(base, adapter).eval(), torch.zeros(H*W,1536), path,
                          input_names=["patches"], output_names=["predictions"],
                          dynamo=False, opset_version=18)


def quantize(path, output):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    model = onnx.load(path)
    quant = MatMulNBitsQuantizer(model, block_size=64, is_symmetric=True)
    quant.process()
    onnx.save(quant.model.model, output)
    print(output, output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path, default=DEFAULT)
    args = parser.parse_args()
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        path = Path(folder)/"float.onnx"
        export(args.base, path, args.adapter)
        quantize(path, args.output)
