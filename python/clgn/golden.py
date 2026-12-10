"""Independent NumPy bit truth-table oracle; no torch/model imports."""
import numpy as np


def gate(a,b,op):
    return ((np.asarray(op,dtype=np.int64)>>(3-(2*a.astype(np.int64)+b.astype(np.int64))))&1).astype(np.uint8)


def validate(net):
    assert net['schema']=='zero7.clgn.v1'
    cfg=net['cfg'];assert cfg['padding']==1 and cfg['tree_depth']==3
    assert cfg['source_channels']==2 and cfg['flatten_order']=='pixel_major'
    assert len(net['convs'])==4 and len(net['head'])==3
    assert cfg['classes'] in (4,10) and cfg['k']>=2 and cfg['routing_groups']==1
    assert net['thr']==[round(256*i/(cfg['thresholds']+1)) for i in range(1,cfg['thresholds']+1)]
    assert [l['k'] for l in net['convs']]==[cfg['k']*f for f in (1,4,16,32)]
    assert [len(l['op']) for l in net['head']]==[cfg['classes']*cfg['k']*f for f in (128,64,32)]
    cin=3*len(net['thr'])
    for l in net['convs']:
        assert l['cin']==cin and l['padding']==1
        ch=np.asarray(l['ch']);pos=np.asarray(l['pos']);ops=np.asarray(l['op'])
        assert ch.shape==pos.shape==(l['k'],8) and ops.shape==(l['k'],7)
        assert ((ch>=0)&(ch<cin)).all() and ((pos>=0)&(pos<9)).all()
        assert ((ops>=0)&(ops<16)).all() and all(len(set(c))<=2 for c in l['ch'])
        cin=l['k']
    nin=4*cin
    for l in net['head']:
        assert len(l['a'])==len(l['b'])==len(l['op'])
        assert all(0<=v<nin for v in l['a']+l['b']) and all(0<=v<16 for v in l['op'])
        nin=len(l['op'])
    assert nin==cfg['classes']*net['group_size']


def infer(images,net,trace=False):
    validate(net);n=len(images)
    assert images.dtype==np.uint8 and images.shape[1:]==(3,32,32)
    x=(images[:,:,None].astype(np.int16)>=np.array(net['thr'])[None,None,:,None,None])
    x=x.reshape(n,-1,32,32).astype(np.uint8);stages={'encoder':x} if trace else {}
    for bi,l in enumerate(net['convs'],1):
        _,c,h,w=x.shape;p=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
        y=np.empty((n,l['k'],h,w),np.uint8)
        for k in range(l['k']):
            a=[p[:,ch,pos//3:pos//3+h,pos%3:pos%3+w] for ch,pos in zip(l['ch'][k],l['pos'][k])]
            ops=l['op'][k];b=[gate(a[2*j],a[2*j+1],ops[j]) for j in range(4)]
            d=[gate(b[2*j],b[2*j+1],ops[4+j]) for j in range(2)]
            y[:,k]=gate(d[0],d[1],ops[6])
        if trace:stages[f'conv{bi}']=y
        x=y[:,:,::2,::2]|y[:,:,::2,1::2]|y[:,:,1::2,::2]|y[:,:,1::2,1::2]
        if trace:stages[f'pool{bi}']=x
    x=x.transpose(0,2,3,1).reshape(n,-1)
    for hi,l in enumerate(net['head'],1):
        x=gate(x[:,l['a']],x[:,l['b']],np.asarray(l['op']))
        if trace:stages[f'head{hi}']=x
    counts=x.reshape(n,net['cfg']['classes'],-1).sum(-1,dtype=np.int64)
    return counts.argmax(-1),counts,stages
