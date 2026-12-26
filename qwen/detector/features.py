"""Cache inputs to Qwen's final MLP projection and residual outputs for CPU LoRA."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel

REVISION = '89644892e4d85e24eaac8bacfd4f463576704203'
H, W = 12, 20
LABELS = ['kick_drum','snare_drum','rack_tom','floor_tom','hi_hat','ride_cymbal','crash_cymbal']


def load_vision(root):
    config = Qwen3VLVisionConfig(**json.loads((root/'config.json').read_text())['vision_config'])
    with torch.device('meta'):
        vision = Qwen3VLVisionModel(config)
    path = root/'visual.safetensors'
    prefix = '' if path.exists() else 'model.visual.'
    with safe_open(path if path.exists() else root/'model.safetensors', framework='pt') as tensors:
        vision.load_state_dict({k: tensors.get_tensor(prefix+k) for k in vision.state_dict()}, assign=True)
    # Rotary frequencies are non-persistent buffers and must be populated on CPU.
    vision.rotary_pos_emb = type(vision.rotary_pos_emb)(config.hidden_size // config.num_heads // 2)
    return vision.eval().requires_grad_(False)


def patches(path):
    with Image.open(path) as im:
        pixels = np.array(im.convert('RGB').resize((16*W,16*H), Image.Resampling.BICUBIC))
    rgb = torch.from_numpy(pixels).float()/127.5-1
    # Each spatial merge group contains four 16x16 patches. Duplicate stills
    # along the temporal axis, matching Qwen's image processor.
    return rgb.reshape(H//2,2,16,W//2,2,16,3).permute(0,3,1,4,6,2,5).unsqueeze(-3).expand(
        -1,-1,-1,-1,-1,2,-1,-1).reshape(H*W,-1)


@torch.no_grad()
def extract(model, paths):
    memory = {}
    def capture_input(m, args):
        memory['mlp'] = args[0]
    def capture_output(m, args, value):
        memory['last'] = value
    def capture_mid(m, args, value):
        memory['mid'] = value
    handles = [model.blocks[-1].mlp.linear_fc2.register_forward_pre_hook(capture_input),
               model.blocks[-1].register_forward_hook(capture_output),
               model.blocks[17].register_forward_hook(capture_mid)]
    try:
        model(torch.cat([patches(p) for p in paths]).to(model.dtype), torch.tensor([[1,H,W]]*len(paths)))
    finally:
        for handle in handles:
            handle.remove()
    return {k:t.reshape(len(paths),H//2,W//2,2,2,-1).permute(0,1,3,2,4,5).reshape(len(paths),H,W,-1).contiguous()
            for k,t in memory.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('datasets',type=Path,nargs='+')
    args=parser.parse_args()
    torch.set_num_threads(4)
    args.cache.mkdir(parents=True,exist_ok=True)
    model=load_vision(args.base)
    paths=[]
    for directory in args.datasets:
        records=json.loads((directory/'train.json').read_text())
        paths.extend(directory/'images'/im['file_name'] for im in records['images'])
    if len(set(p.stem for p in paths))!=len(paths):
        raise ValueError('Use distinct image IDs across datasets')
    for i in range(0,len(paths),4):
        batch=paths[i:i+4]
        out=extract(model,batch)
        for j,path in enumerate(batch):
            save_file({k:t[j].clone() for k,t in out.items()},args.cache/(path.stem+'.safetensors'))
        print(i+len(batch),len(paths),flush=True)
