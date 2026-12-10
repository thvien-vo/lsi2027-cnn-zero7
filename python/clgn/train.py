"""Contest training: reproducible split, effective batch 128, hard-val selection.
Test arrays are read only by evaluate.py after the run is complete.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse,json,random,time,hashlib,sys
import numpy as np
import torch
from torch.nn import functional as F
from .model import CLGN,preset,describe

ROOT=Path(__file__).resolve().parents[2]


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def augment(x):
    # Per-image crop/flip, unlike the shared crop offset in inherited L02.
    n=len(x);p=F.pad(x.float(),(4,4,4,4),mode='reflect').to(torch.uint8)
    dy=torch.randint(0,9,(n,1,1));dx=torch.randint(0,9,(n,1,1))
    yy=dy+torch.arange(32)[None,:,None];xx=dx+torch.arange(32)[None,None,:]
    out=p[torch.arange(n)[:,None,None],:,yy,xx].permute(0,3,1,2).contiguous()
    return torch.where((torch.rand(n)<.5)[:,None,None,None],out.flip(3),out)


@torch.no_grad()
def score(model,x,y,batch=128):
    model.eval();hard=soft=0
    for i in range(0,len(x),batch):
        xb=x[i:i+batch].cuda();yb=y[i:i+batch].cuda()
        hard+=int((model(xb,True).argmax(1)==yb).sum())
        soft+=int((model(xb,False).argmax(1)==yb).sum())
    return hard/len(x),soft/len(x)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preset',default='contest4_k16')
    ap.add_argument('--epochs',type=int,default=100);ap.add_argument('--micro-batch',type=int,default=32)
    ap.add_argument('--data',type=Path,required=True,help='Existing four_classes.npz cache; never downloaded automatically')
    ap.add_argument('--split',type=Path,default=ROOT/'models/clgn/b0_ep181/split_indices.npz')
    ap.add_argument('--run',help='New output directory for a fresh reproducible run')
    ap.add_argument('--benchmark',action='store_true');ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();cfg=preset(args.preset);assert cfg.classes==4,'Training run is contest-only'
    assert args.epochs>0 and args.micro_batch>0
    seed_all(cfg.seed);m=CLGN(cfg).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.02,weight_decay=.002)
    run=Path(args.run).resolve() if args.run else ROOT/'reports/clgn/training'/cfg.name
    run.mkdir(parents=True,exist_ok=True)
    if (run/'latest.pt').exists() and not(args.resume or args.benchmark):
        raise FileExistsError('Preserving existing run; use --resume or --run with a new directory')
    info=dict(**describe(cfg),python=sys.version,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
              augmentation='per_image_reflect_crop4_horizontal_flip',batch_size=128,
              micro_batch=args.micro_batch,lr=.02,weight_decay=.002,deterministic=True,
              selection='validation_hard_first_max',training_epochs=args.epochs)
    (run/('benchmark_environment.json' if args.benchmark else 'environment.json')).write_text(json.dumps(info,indent=2))
    if args.benchmark:
        x=torch.randint(0,256,(128,3,32,32),dtype=torch.uint8)
        y=torch.arange(128).cuda()%4
        for j in range(3):
            start=time.perf_counter();opt.zero_grad()
            for i in range(0,128,args.micro_batch):
                loss=F.cross_entropy(m(x[i:i+args.micro_batch].cuda())/cfg.tau,y[i:i+args.micro_batch])
                (loss*len(x[i:i+args.micro_batch])/128).backward()
            opt.step();torch.cuda.synchronize()
            print('BENCH',j,'seconds',time.perf_counter()-start,'peak_MB',torch.cuda.max_memory_allocated()/2**20,flush=True)
        return
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == '38a151b1b389b18b531712bd87d10aed037c1b3247edfcdfdbedf4d81d00592c', 'Baseline data cache hash mismatch'
    with np.load(args.data) as d:x=torch.from_numpy(d['train_all_x']);y=torch.from_numpy(d['train_all_y'])
    split=np.load(args.split);vi=torch.from_numpy(split['validation_indices']);ti=torch.from_numpy(split['train_indices'])
    assert len(vi)==2000 and len(ti)==18000 and len(set(vi.tolist()+ti.tolist()))==len(x)
    xtr,ytr=x[ti],y[ti];xv,yv=x[vi],y[vi]
    np.savez_compressed(run/'split_indices.npz',train_indices=ti.numpy(),validation_indices=vi.numpy())
    history=[];best=-1;bestep=0;start_ep=1
    if args.resume:
        ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
        assert ck['cfg']==info['config'];m.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer'])
        history=ck['history'];best=ck['best'];bestep=ck['best_epoch'];start_ep=ck['epoch']+1
        random.setstate(ck['random']);np.random.set_state(ck['numpy']);torch.set_rng_state(ck['torch'])
        torch.cuda.set_rng_state_all(ck['cuda'])
    print('TRAIN_START',json.dumps(info),flush=True)
    for ep in range(start_ep,args.epochs+1):
        start=time.time();m.train();order=torch.randperm(len(xtr));ls=0
        for j in range(0,len(order),128):
            bi=order[j:j+128];opt.zero_grad();xb=augment(xtr[bi]);yb=ytr[bi].cuda()
            for i in range(0,len(bi),args.micro_batch):
                xx=xb[i:i+args.micro_batch].cuda();yy=yb[i:i+args.micro_batch]
                loss=F.cross_entropy(m(xx)/cfg.tau,yy)
                (loss*len(xx)/len(bi)).backward();ls+=float(loss.detach())*len(xx)
            opt.step()
        va,vs=score(m,xv,yv,args.micro_batch);improved=va>best
        if improved:best=va;bestep=ep
        row=dict(epoch=ep,loss=ls/len(xtr),val_hard=va,val_soft=vs,best=best,best_epoch=bestep,seconds=time.time()-start)
        history.append(row)
        ck=dict(cfg=info['config'],state=m.state_dict(),optimizer=opt.state_dict(),history=history,
                epoch=ep,best=best,best_epoch=bestep,random=random.getstate(),numpy=np.random.get_state(),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
        torch.save(ck,run/'latest.pt')
        if improved:
            torch.save(ck,run/'best.pt');(run/'best.json').write_text(json.dumps(m.export(),separators=(',',':')))
        (run/'history.json').write_text(json.dumps(history,indent=2))
        print('EPOCH',json.dumps(row),flush=True)
    print('TRAIN_DONE validation_only best',best,'epoch',bestep,flush=True)


if __name__=='__main__':main()
