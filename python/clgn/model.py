"""Explicit CLGN: padded depth-3 logic trees, max-t-conorm pool, three gate heads.

Paper: Petersen et al. 2411.04732v1, Sec.3 and App.A.1.1/A.2.
Contest preset is an adaptation, not a reproduction of the reported CIFAR-10 score.
Gate IDs enumerate truth-table rows 11,10,01,00 from least significant bit.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    name: str = 'contest4_k16'
    classes: int = 4
    k: int = 16
    thresholds: int = 3
    seed: int = 2027
    tau: float = math.sqrt(512/1024)*20
    padding: int = 1
    tree_depth: int = 3
    source_channels: int = 2
    flatten_order: str = 'pixel_major'
    routing_groups: int = 1

    @property
    def widths(self): return [self.k,4*self.k,16*self.k,32*self.k]
    @property
    def heads(self): return [128*self.k*self.classes,64*self.k*self.classes,32*self.k*self.classes]
    @property
    def thr(self): return [round(256*i/(self.thresholds+1)) for i in range(1,self.thresholds+1)]
    def validate(self):
        assert self.classes in (4,10) and self.k>=2 and 1<=self.thresholds<=31
        assert self.padding==1 and self.tree_depth==3 and self.source_channels==2
        assert self.flatten_order=='pixel_major' and self.routing_groups==1
        assert self.tau>0 and len(set(self.thr))==self.thresholds
        return self


def preset(name):
    if name=='paper_s10': return Config(name=name,classes=10,k=32,tau=20).validate()
    if name=='contest4_k8': return Config(name=name,k=8,tau=10).validate()
    if name=='contest4_k16': return Config().validate()
    raise ValueError(name)


def encode(x,thr):
    t=torch.as_tensor(thr,dtype=torch.int16,device=x.device)
    return (x.to(torch.int16)[:,:,None]>=t[None,None,:,None,None]).flatten(1,2).float()


# Coefficients of multilinear interpolation of each 2-input truth table.
# Independently checked against bit-index truth tables in verify.py.
COEF=torch.tensor([[((op>>3)&1), ((op>>1)&1)-((op>>3)&1),
                    ((op>>2)&1)-((op>>3)&1),
                    (op&1)-((op>>1)&1)-((op>>2)&1)+((op>>3)&1)]
                   for op in range(16)],dtype=torch.float32)


def gate(a,b,z,hard):
    co=COEF.to(device=z.device,dtype=z.dtype)
    w=co[z.argmax(-1)] if hard else torch.softmax(z,-1)@co
    return w[...,0]+w[...,1]*a+w[...,2]*b+w[...,3]*a*b


class TreeConv(nn.Module):
    def __init__(self,cin,k,rng):
        super().__init__();self.cin=cin;self.k=k
        ch=np.empty((k,8),dtype=np.int64);pos=np.empty_like(ch)
        for i in range(k):
            channels=rng.choice(cin,2,replace=False)
            ch[i]=channels[rng.integers(2,size=8)]
            pos[i]=rng.integers(9,size=8)
        self.register_buffer('ch',torch.from_numpy(ch));self.register_buffer('pos',torch.from_numpy(pos))
        self.z=nn.Parameter(torch.zeros(k,7,16));self.z.data[:,:,3]=5

    def forward(self,x,hard=False):
        n,c,h,w=x.shape
        padded=F.pad(x,(1,1,1,1),value=0)
        # Gather only selected leaf planes, not a full 9*C unfolding.
        flat=padded.flatten(2)
        offset=(torch.arange(h,device=x.device)[:,None]*(w+2)+torch.arange(w,device=x.device)[None,:])
        off=(self.pos//3*(w+2)+self.pos%3)[...,None,None]+offset
        base=flat[:,self.ch.flatten()].reshape(n,self.k,8,-1)
        leaf=torch.gather(base,3,off.reshape(1,self.k,8,h*w).expand(n,-1,-1,-1))
        leaf=leaf.reshape(n,self.k,8,h,w)
        z=self.z.view(1,self.k,7,1,1,16)
        a=gate(leaf[:,:,0::2],leaf[:,:,1::2],z[:,:,:4],hard)
        b=gate(a[:,:,0::2],a[:,:,1::2],z[:,:,4:6],hard)
        return gate(b[:,:,0],b[:,:,1],z[:,:,6],hard)


class GateLayer(nn.Module):
    def __init__(self,nin,nout,rng):
        super().__init__()
        p=np.concatenate([rng.permutation(nin) for _ in range(math.ceil(2*nout/nin))])
        self.register_buffer('ia',torch.from_numpy(p[:nout].copy()))
        self.register_buffer('ib',torch.from_numpy(p[nout:2*nout].copy()))
        self.z=nn.Parameter(torch.zeros(nout,16));self.z.data[:,3]=5
    def forward(self,x,hard=False):return gate(x[:,self.ia],x[:,self.ib],self.z,hard)


class CLGN(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg.validate();rng=np.random.default_rng(cfg.seed)
        self.convs=nn.ModuleList();cin=3*cfg.thresholds
        for k in cfg.widths:self.convs.append(TreeConv(cin,k,rng));cin=k
        self.head=nn.ModuleList();nin=4*cfg.widths[-1]
        for nout in cfg.heads:self.head.append(GateLayer(nin,nout,rng));nin=nout

    def forward(self,x,hard=False,trace=False):
        x=encode(x,self.cfg.thr);stages={'encoder':x} if trace else {}
        for i,c in enumerate(self.convs,1):
            x=c(x,hard)
            if trace:stages[f'conv{i}']=x
            x=F.max_pool2d(x,2)
            if trace:stages[f'pool{i}']=x
        x=x.permute(0,2,3,1).reshape(len(x),-1)
        for i,h in enumerate(self.head,1):
            x=h(x,hard)
            if trace:stages[f'head{i}']=x
        counts=x.reshape(len(x),self.cfg.classes,-1).sum(-1)
        return (counts,stages) if trace else counts

    def export(self):
        return dict(schema='zero7.clgn.v1',cfg=asdict(self.cfg),thr=self.cfg.thr,
                    convs=[dict(cin=c.cin,k=c.k,padding=1,ch=c.ch.tolist(),pos=c.pos.tolist(),
                                op=c.z.argmax(-1).tolist()) for c in self.convs],
                    head=[dict(a=h.ia.tolist(),b=h.ib.tolist(),op=h.z.argmax(-1).tolist()) for h in self.head],
                    group_size=self.cfg.heads[-1]//self.cfg.classes,
                    class_names=['cat','dog','deer','horse'] if self.cfg.classes==4 else
                    ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'])


def describe(cfg):
    shapes=[];hw=32;cin=3*cfg.thresholds
    for k in cfg.widths:
        shapes.append(dict(input=[hw,hw,cin],conv=[hw,hw,k],pool=[hw//2,hw//2,k]));hw//=2;cin=k
    return dict(config=asdict(cfg),shapes=shapes,flatten=4*cfg.widths[-1],heads=cfg.heads,
                group_size=cfg.heads[-1]//cfg.classes,
                count_width=(cfg.heads[-1]//cfg.classes).bit_length(),
                logical_gates=sum(cfg.widths)*7+sum(cfg.heads))
