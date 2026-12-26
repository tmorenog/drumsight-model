"""Fit a rank-8 LoRA and a detection head on cached Qwen3-VL features."""
import argparse
import json
import math
from pathlib import Path
import torch
from safetensors.torch import save_file
from features import REVISION, LABELS
from detector import Detector, target, records, partition, loss, batch


def additional_records(folders, original):
    """Accept training-only COCO boxes, keeping the render splits unchanged."""
    stems = {Path(im['file_name']).stem for im, _ in original}
    reserved = {im['kit'] for im, _ in original}
    extra = []
    for folder in folders:
        data = json.loads((folder/'train.json').read_text())
        categories = {c['id']: c['name'] for c in data['categories']}
        images = {im['id']: im for im in data['images']}
        if not images or len(images) != len(data['images']):
            raise ValueError('Expected unique image IDs in each additional dataset')
        targets = {key: [] for key in images}
        for ann in data['annotations']:
            im = images[ann['image_id']]
            label = categories[ann['category_id']]
            if label not in LABELS or ann.get('iscrowd', 0):
                raise ValueError(f'Unsupported class or crowd annotation: {label}')
            x, y, w, h = ann['bbox']
            W, H = im['width'], im['height']
            if not all(math.isfinite(n) for n in (x,y,w,h,W,H)) or not (
                    0 <= x < x+w <= W and 0 <= y < y+h <= H):
                raise ValueError(f'Invalid bounding box in {im["file_name"]}')
            targets[im['id']].append((LABELS.index(label), (x/W,y/H,(x+w)/W,(y+h)/H)))
        for im in images.values():
            stem = Path(im['file_name']).stem
            if stem in stems or im.get('kit') in reserved or im.get('split','train') != 'train':
                raise ValueError(f'Reused image, reserved kit or non-training split: {stem}')
            if not targets[im['id']]:
                raise ValueError(f'No instrument labels for {stem}')
            stems.add(stem)
            extra.append((im, targets[im['id']]))
    return extra


def train(cache, entries, output, epochs, additional=()):
    torch.manual_seed(134)
    torch.set_num_threads(3)
    model=Detector()
    train_entries=partition(entries,'train')
    if len(train_entries)!=172:
        raise ValueError('Expected all 172 training kits from the two rendered sets')
    train_entries.extend(additional_records(additional, entries))
    print("Training images:", len(train_entries), flush=True)
    samples=batch(cache,train_entries)
    targets=torch.stack([target(items) for _,items in train_entries])
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    for epoch in range(1,epochs+1):
        total = 0
        for ids in torch.randperm(len(train_entries)).split(12):
            inputs=[f[ids] for f in samples]
            y=targets[ids]
            if torch.rand(())<.5:
                inputs=[x.flip(2) for x in inputs]
                y=y.flip(4)
                y[:,:,1].neg_()
            opt.zero_grad()
            error=loss(model(*inputs),y)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            total+=error.item()*len(ids)
        schedule.step()
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(epoch, total/len(train_entries), 'LoRA norm', model.up.weight.detach().norm().item(),flush=True)
            save_file(model.state_dict(),output,metadata={'base':REVISION,'epoch':str(epoch),
                       'target':'visual.blocks.23.mlp.linear_fc2','rank':'8'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('extra',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--additional', action='append', type=Path, default=[])
    parser.add_argument('--epochs',type=int,default=40)
    args=parser.parse_args()
    if args.epochs<1:
        parser.error("--epochs must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    original=Path(__file__).resolve().parents[2]/'datasets/synthetic-100-v1'
    train(args.cache,records([original,args.extra]),args.output,args.epochs,args.additional)
