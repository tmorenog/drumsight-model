"""Low-rank adaptation for a vision-only instrument box detector."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from features import LABELS, W, H


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(4096, 8, bias=False)
        self.up = nn.Linear(8, 1024, bias=False)
        nn.init.zeros_(self.up.weight)
        self.proj = nn.Linear(2048, 96)
        self.head = nn.Sequential(
            nn.BatchNorm2d(96), nn.GELU(), nn.Conv2d(96, 96, 3, padding=1),
            nn.BatchNorm2d(96), nn.GELU(), nn.Conv2d(96, 96, 3, padding=1),
            nn.BatchNorm2d(96), nn.GELU(), nn.Conv2d(96, len(LABELS)*5, 1))
        self.dropout = nn.Dropout(.16)

    def forward(self, mid, last, mlp):
        # The original final fc2 output (including residual) is already in last.
        # Adding B(A(x)) here equals adding B@A to the frozen fc2 weights.
        tuned = last + self.up(self.down(mlp))
        x = torch.cat((mid.asinh(), tuned.asinh()), dim=-1)
        z = self.proj(self.dropout(F.layer_norm(x, (2048,))))
        return self.head(z.permute(0,3,1,2)).reshape(-1,len(LABELS),5,H,W)


def records(datasets):
    entries = []
    seen = set()
    for directory in datasets:
        source = json.loads((Path(directory)/'train.json').read_text())
        categories = {c['id']: c['name'] for c in source['categories']}
        for im in source['images']:
            if im['kit'] in seen:
                raise ValueError('Repeated kit in this single-view experiment')
            seen.add(im['kit'])
            items = []
            for a in source['annotations']:
                label = categories[a['category_id']]
                if a['image_id'] != im['id'] or label not in LABELS:
                    continue
                x,y,w,h = a['bbox']
                items.append((LABELS.index(label), (x/im['width'], y/im['height'],
                              (x+w)/im['width'],(y+h)/im['height'])))
            entries.append((im,items))
    return entries


def partition(entries, split):
    ranges = {'train': [(10000,10100), (20014,20086)], 'dev': [(20000,20014)],
              'test': [(20086,20100)]}[split]
    return [(im,items) for im,items in entries if any(a<=im['kit']<b for a,b in ranges)]


def target(items):
    result = torch.zeros(len(LABELS), 5, H, W)
    for cls,(left,top,right,bottom) in items:
        u,v = W*(left+right)/2, H*(top+bottom)/2
        for y in range(max(0,int(v)-1),min(H,int(v)+2)):
            for x in range(max(0,int(u)-1),min(W,int(u)+2)):
                dx,dy = u-x-.5, v-y-.5
                if dx*dx+dy*dy <= .85**2:
                    result[cls,:,y,x] = torch.tensor([1,dx,dy,right-left,bottom-top])
    return result


def loss(pred,y):
    mask=y[:,:,0].bool()
    logit=pred[:,:,0]
    ce=F.binary_cross_entropy_with_logits(logit,mask.float(),reduction='none')
    focal=(ce*(logit.sigmoid()-mask.float()).square()).sum()/mask.sum().clamp_min(1)
    offset=(pred[:,:,1:3].tanh()-y[:,:,1:3]).abs().sum(dim=2)
    size=(pred[:,:,3:].sigmoid()-y[:,:,3:]).abs().sum(dim=2)
    return focal+(offset+6*size)[mask].mean()


def batch(cache,entries):
    features=[load_file(Path(cache)/(Path(im['file_name']).stem+'.safetensors')) for im,_ in entries]
    return [torch.stack([d[k] for d in features]).float() for k in ('mid','last','mlp')]


def infer(model, features):
    with torch.no_grad():
        return model(*features)
