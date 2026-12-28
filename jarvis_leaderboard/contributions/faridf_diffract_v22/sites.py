import numpy as np,torch
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
B=48
def context(c,p,H):
    l=np.sqrt(H.diagonal(axis1=1,axis2=2))
    cos=H[:,[1,0,0],[2,2,1]]/(l[:,[1,0,0]]*l[:,[2,2,1]])
    vol=np.sqrt(np.linalg.det(H))
    return torch.tensor(np.c_[np.log1p(c),p[:,:,0]/90,np.sqrt(p[:,:,1]),np.log(l),cos,np.log(vol/c.sum(1))],dtype=torch.float32)
class Sites(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx=nn.Sequential(nn.Linear(165,192),nn.SiLU(),nn.Linear(192,96))
        self.mult=nn.Linear(96,20)
        self.el=nn.Embedding(119,24)
        self.prev=nn.Embedding(B+1,12)
        self.pos=nn.Embedding(20,12)
        self.gru=nn.GRU(72,96,batch_first=True)
        self.head=nn.Linear(96,3*B)
    def step(self,h,z,prev,idx):
        x=torch.cat([self.el(z),self.prev(prev).flatten(-2),self.pos(idx)],-1)
        o,h=self.gru(x,h)
        return self.head(o).reshape(*z.shape,3,B),h
if __name__=='__main__':
    import sys,time
    torch.manual_seed(37);start=time.time()
    ids=np.random.default_rng(42).permutation(73374)[8000:-3000]
    z=np.load('data/train_cache.npz');r=np.load('/tmp/bench_train_bcang.npz')
    l=np.stack([r[k][ids] for k in 'abc'],1)
    H=np.tile(np.eye(3),(len(ids),1,1))
    H[:,[0,0,1],[1,2,2]]=np.cos(np.deg2rad(np.stack([r[k][ids] for k in ['gamma','beta','alpha']],1)))
    H=(H+H.transpose(0,2,1)-np.eye(3))*l[:,:,None]*l[:,None,:]
    c=z['counts'][ids];f=context(c,z['peaks'][ids],H)
    Z=z['atom_Z'][ids].astype(int);o=np.argsort(-Z,axis=1,kind='stable')
    a=np.arange(len(ids))[:,None];xyz=z['atom_xyz'][ids][a,o];Z=torch.tensor(Z[a,o])
    y=torch.tensor(np.rint((xyz-xyz[:,:1])*B).astype(int)%B)
    prev=torch.cat([torch.full_like(y[:,:1],B),y[:,:-1]],1)
    mult=torch.tensor(np.rint((Z.numpy()>0).sum(1)/c.sum(1)).astype(int)-1)
    assert mult.min()>=0 and mult.max()<20 and torch.isfinite(f).all()
    model=Sites();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(10):
        sums=[]
        for i in torch.randperm(len(ids)).split(256):
            h=model.ctx(f[i]);zz=Z[i];m=int((zz>0).sum(1).max())
            logits,_=model.step(h[None],zz[:,:m],prev[i,:m],torch.arange(m).expand(len(i),m))
            active=zz[:,:m]>0;active[:,0]=False
            loss=nn.functional.cross_entropy(logits[active].flatten(0,1),y[i,:m][active].flatten())+nn.functional.cross_entropy(model.mult(h),mult[i])
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();sums.append(loss.item())
        print(epoch,np.mean(sums),time.time()-start)
    with Path(__file__).with_name('sites.npz').open('xb') as out:np.savez_compressed(out,**{k:v.numpy() for k,v in model.state_dict().items()})
