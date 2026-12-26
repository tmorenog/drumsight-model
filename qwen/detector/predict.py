"""Predict bounding boxes for the DrumSight kit importer."""
import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from detector import Detector
from features import H, W, REVISION, load_vision, extract

DEFAULT = Path(__file__).with_name('drum-v1.safetensors')
NAMES=['Kick','Snare','Rack tom','Floor tom','Hi-hat','Ride','Crash']
COLORS=['#b69bff','#ffca54','#44f3c3','#69adff','#ff8693','#ff9944','#be9bff']
VIEWS=['unknown','front','rear','overhead','side']
THRESHOLD=.60


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda d:(d[2]-d[0])*(d[3]-d[1])
    return inter/max(area(a)+area(b)-inter,1e-9)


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


def layout(candidates,view,lefty,mirror):
    """A bounded adjustment around a detected snare, never a fabricated box."""
    snare=next((box for score,c,box in candidates if c==1 and score>=.45),None)
    if snare is None or view not in ('front','rear'):
        return candidates
    sign=(-1 if view=='front' else 1)*(-1 if lefty!=mirror else 1)
    result=[]
    for score,c,box in candidates:
        if c in (3,4,5):
            distance=(box[0]+box[2]-snare[0]-snare[2])/2
            direction=sign*(-1 if c==4 else 1)
            score+=.065*math.tanh(distance*direction/.08)
        result.append((min(score,1.),c,box))
    return sorted(result,reverse=True)


def select(candidates,threshold=THRESHOLD):
    chosen=[]
    for score,c,box in candidates:
        if score<threshold:
            break
        if any(iou(box,b)>(.35 if c==k else .65) for _,k,b in chosen):
            continue
        chosen.append((score,c,box))
        if len(chosen)==12:
            break
    return chosen


def kit(result):
    output=[]
    counts={}
    for score,cls,box in result:
        counts[cls]=counts.get(cls,0)+1
        suffix=f' {counts[cls]}' if counts[cls]>1 else ''
        output.append(dict(name=NAMES[cls]+suffix,box=[round(v,6) for v in box],
                           color=COLORS[cls],score=round(score,4)))
    return output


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
