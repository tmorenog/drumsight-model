"""CPU inference for a single 320 by 192 frame."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .decode import kit, layout, select

H, W = 12, 20
THRESHOLD = .30


def load(path=Path(__file__).with_name("drum.onnx")):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def patches(image):
    image = image.convert("RGB").resize((16*W, 16*H), Image.Resampling.BICUBIC)
    rgb = np.asarray(image, dtype=np.float32)/127.5 - 1
    spatial = rgb.reshape(H//2,2,16,W//2,2,16,3).transpose(0,3,1,4,6,2,5)
    return np.repeat(spatial[..., None, :, :], 2, axis=-3).reshape(H*W,-1)


def proposals(session, image):
    pred, = session.run(None, {"patches": patches(image)})
    scores = 1/(1+np.exp(-pred[:,0]))
    offsets = np.tanh(pred[:,1:3])
    sizes = .5/(1+np.exp(-pred[:,3:]))
    result = []
    for c,j,i in np.argwhere(scores > .15).tolist():
        x = (i+.5+float(offsets[c,0,j,i]))/W
        y = (j+.5+float(offsets[c,1,j,i]))/H
        rx,ry = sizes[c,:,j,i].tolist()
        box = [max(0,x-rx),max(0,y-ry),min(1,x+rx),min(1,y+ry)]
        if box[2]-box[0]>.024 and box[3]-box[1]>.024:
            result.append((float(scores[c,j,i]),c,box))
    return sorted(result, reverse=True)


def predict(session, image, view, lefty, mirror):
    return kit(select(layout(proposals(session, image), view, lefty, mirror), THRESHOLD))
