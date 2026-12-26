"""Predict bounding boxes for the DrumSight kit importer."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from detector import Detector
from features import H, W, REVISION, load_vision, extract

from serverless.runtime.decode import THRESHOLD, VIEWS, iou, layout, select, kit

DEFAULT = Path(__file__).with_name('drum-v1.safetensors')


def proposals(pred):
    scores=pred[:,0].sigmoid()
    values=pred[:,1:3].tanh()
    sizes=pred[:,3:].sigmoid()
    result=[]
    for c,j,i in (scores>.15).nonzero().tolist():
        x=(i+.5+values[c,0,j,i].item())/W
        y=(j+.5+values[c,1,j,i].item())/H
        rx,ry=(v/2 for v in sizes[c,:,j,i].tolist())
        box=[max(0,x-rx),max(0,y-ry),min(1,x+rx),min(1,y+ry)]
        if box[2]-box[0]>.024 and box[3]-box[1]>.024:
            result.append((scores[c,j,i].item(),c,box))
    return sorted(result,reverse=True)


class Predictor:
    def __init__(self,base,adapter=DEFAULT):
        torch.set_num_threads(3)
        with safe_open(adapter, framework="pt") as tensors:
            metadata = tensors.metadata() or {}
            if metadata.get("base") != REVISION:
                raise ValueError("Expected a DrumSight adapter for the pinned Qwen vision model")
        self.vision=load_vision(Path(base))
        self.model=Detector().eval()
        self.model.load_state_dict(load_file(adapter))

    @torch.inference_mode()
    def predict(self,image_path,view='unknown',lefty=False,mirror=False):
        sample=extract(self.vision,[image_path])
        pred=self.model(**{k:v.float() for k,v in sample.items()})[0]
        return kit(select(layout(proposals(pred),view,lefty,mirror)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('image',type=Path)
    parser.add_argument('--adapter',type=Path,default=DEFAULT)
    parser.add_argument('--view',choices=VIEWS,default='unknown')
    parser.add_argument('--lefty',action='store_true')
    parser.add_argument('--mirror',action='store_true')
    args=parser.parse_args()
    print(json.dumps(Predictor(args.base,args.adapter).predict(args.image,args.view,args.lefty,args.mirror),indent=2))
