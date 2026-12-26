"""Fit a rank-8 LoRA and a detection head on cached Qwen3-VL features."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file
from features import REVISION
from detector import Detector, target, records, partition, loss, batch


def train(cache, entries, output, epochs):
    torch.manual_seed(134)
    torch.set_num_threads(3)
    model=Detector()
    train_entries=partition(entries,'train')
    if len(train_entries)!=172:
        raise ValueError('Expected all 172 training kits from the two rendered sets')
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
    parser.add_argument('--epochs',type=int,default=40)
    args=parser.parse_args()
    if args.epochs<1:
        parser.error("--epochs must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    original=Path(__file__).resolve().parents[2]/'datasets/synthetic-100-v1'
    train(args.cache,records([original,args.extra]),args.output,args.epochs)
