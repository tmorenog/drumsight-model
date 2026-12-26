"""Score one-to-one class matches at IoU >= 0.50 using the same render split."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file
from detector import Detector, partition, records, batch, infer
from predict import DEFAULT, THRESHOLD, iou, proposals, layout, select

CAMERA={'three_quarter':'front','audience_front':'front','low_kick':'front',
        'behind_high':'rear','drummer_pov':'rear','side':'side','overhead':'overhead'}


def score(entries, raw, threshold, spatial):
    tp=count=total=0
    for (im,truth),candidates in zip(entries,raw,strict=True):
        remaining=list(truth)
        total+=len(remaining)
        if spatial:
            candidates=layout(candidates,CAMERA[im['camera']],im['left_handed_layout'],False)
        for _,label,box in select(candidates,threshold):
            count+=1
            best=max(((iou(box,b),i) for i,(k,b) in enumerate(remaining) if k==label),default=(0,None))
            if best[0]>=.5:
                tp+=1
                remaining.pop(best[1])
    return dict(matches=tp,predictions=count,targets=total,precision=round(tp/max(count,1),4),
                recall=round(tp/max(total,1),4),f1=round(2*tp/max(count+total,1),4))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('extra',type=Path)
    parser.add_argument('--adapter',type=Path,default=DEFAULT)
    parser.add_argument('--split',choices=['dev','test'],default='dev')
    args=parser.parse_args()
    torch.set_num_threads(3)
    entries=partition(records([args.extra]),args.split)
    if len(entries)!=14:
        raise ValueError('Expected all 14 evaluation images')
    model=Detector().eval()
    model.load_state_dict(load_file(args.adapter))
    raw=[proposals(p) for p in infer(model,batch(args.cache,entries))]
    for threshold in ([.25,.30,.35,.40,.45,.5,.55,.6] if args.split=='dev' else [THRESHOLD]):
        for spatial in [False,True]:
            print(threshold,spatial,score(entries,raw,threshold,spatial))
