import argparse,csv,io,json,zipfile,itertools
from pathlib import Path
import numpy as np,torch
from generator import parse,ELEMENTS,generate_batch,H_UNIQUE
from basis import score,reduce,spectrum
from sites import Sites,context,B
model=Sites()
with np.load(Path(__file__).with_name('sites.npz')) as s:model.load_state_dict({k:torch.tensor(s[k]) for k in s.files})
model.eval()

def cell(c,p,r,v,grid):
    if len(r)==0:
        a=np.exp(grid[np.searchsorted(v.cumsum(),.5)])
        scale=np.sqrt(18*c.sum()/a)
        return np.diag([a,scale,scale])
    lw=2*r[:,6]-1300*r[:,7]+.55*r[:,5]+.35*r[:,8]+.22*r[:,9]
    keep=[];seen=set()
    for i in np.argsort(-lw):
        key=tuple(r[i,10:].round(3))
        if key in seen:continue
        seen.add(key);keep.append(i)
        if len(keep)==12:break
    m=r[keep,10:][:,[0,1,2,1,3,4,2,4,5]].reshape(-1,3,3)
    L,W=score(m,np.tile(c,(len(m),1)).astype(float),np.tile(p,(len(m),1,1)))
    W*=np.exp(lw[keep]-lw[keep].max())[:,None]
    W*=np.interp(np.log(L),grid,v,left=0,right=0)**.2
    o=L.ravel().argsort();t=W.ravel()[o].cumsum()
    a=L.ravel()[o[np.searchsorted(t,t[-1]/2)]]
    R=reduce(m);l,V=spectrum(R,36)
    # Complete the chosen primitive vector to a right-handed integral basis.
    for j in np.argsort(-np.max(W*np.exp(-abs(L-a)*100),axis=1)):
        u=V[j,np.argmin(abs(l[j]-a))]
        det=np.cross(u,V[j])@V[j].T
        ii,jj=np.where(abs(det)==1)
        if not len(ii):continue
        b=np.argmin(l[j,ii]**2+l[j,jj]**2)
        U=np.stack([u,V[j,ii[b]],V[j,jj[b]]*det[ii[b],jj[b]]])
        return np.linalg.cholesky(U@R[j]@U.T)
    raise ValueError('Basis completion failed')

shift=np.array(list(itertools.product([-1,0,1],repeat=3)))
def distances(X,A):
    i,j=np.triu_indices(X.shape[1],1)
    if not len(i):return np.full((len(X),1),100.)
    d=X[:,i]-X[:,j];d-=np.rint(d)
    return np.sqrt(np.min(np.sum(((d[:,:,None]+shift)@A)**2,axis=-1),axis=2))
@torch.inference_mode()
def sites(c,p,A):
    torch.manual_seed(37)
    h=model.ctx(context(c[None],p[None],(A@A.T)[None]))
    mult=int(model.mult(h)[0,:max(1,20//int(c.sum()))].argmax())+1
    Z=np.repeat(np.arange(1,119),c.astype(int)*mult)[::-1].copy()
    n=len(Z);N=48;state=h.expand(N,-1).contiguous()[None]
    prev=torch.full((N,1,3),B);xyz=[]
    for i,z in enumerate(Z):
        logits,state=model.step(state,torch.full((N,1),int(z)),prev,torch.full((N,1),i))
        probs=logits.reshape(-1,B).softmax(1)
        prev=torch.multinomial(probs,1).reshape(N,1,3)
        if i==0:prev.zero_()
        xyz.append(prev.numpy()/B)
    X=np.concatenate(xyz,1)
    # Add continuous proposals when the discrete samples collapse onto one site.
    X[N//2:,1:]=(X[N//2:,1:]+np.random.default_rng(37).normal(size=X[N//2:,1:].shape)*np.linspace(.01,.32,N//2)[:,None,None])%1
    D=distances(X,A)
    repair=D.min(1).max()<.85
    if repair:
        # Keep the learned site unless it clashes. Choose the closest safe offset.
        offsets=np.array(list(itertools.product(range(-4,5),repeat=3)))/9.
        offsets=offsets[np.argsort(np.linalg.norm(np.einsum('ij,jk->ik',offsets,A),axis=1),kind='stable')]
        for i in range(1,n):
            y=(X[0,i]+offsets)%1
            d=y[:,None]-X[0,:i];d-=np.rint(d)
            sep=np.full(len(y),np.inf)
            for t in shift:
                sep=np.minimum(sep,np.min(np.sum(((d+t)@A)**2,axis=2),axis=1))
            ok=np.flatnonzero(sep>=1.15**2)
            X[0,i]=y[ok[0] if len(ok) else sep.argmax()]
        D=distances(X,A)
    # Approximate kinematic intensities at observed lines, atomic number scattering.
    q=np.linalg.norm(H_UNIQUE@np.linalg.inv(A).T,axis=1)
    p=p[p[:,0]>0];obs=2*np.sin(np.deg2rad(p[:,0]/2))/1.54184
    hkl=H_UNIQUE[abs(q[None]-obs[:,None]).argmin(1)]
    amp=np.exp(2j*np.pi*(X@hkl.T))
    I=abs((amp*Z[None,:,None]).sum(1))**2/obs[None]**2
    loss=np.mean((np.sqrt(I/I.max(1,keepdims=True).clip(1e-8))-np.sqrt(p[:,1]))**2,1)
    cost=loss+2*np.maximum(1.55-D,0).sum(1)+100*(D.min(1)<.85)
    best=int(cost.argmin())
    return Z,X[best],("repaired" if repair and best==0 else "perturbed" if best>=N//2 else "neural")

def output(A,Z,X):
    L=np.linalg.norm(A,axis=1);u=A/L[:,None]
    ang=np.rad2deg(np.arccos(np.clip((u@u.T)[[1,0,0],[2,2,1]],-1,1)))
    el,count=np.unique(Z,return_counts=True)
    fmt=lambda r:' '.join('%.12f'%v for v in r)
    lines=['Generated crystal','1.0',*map(fmt,A),' '.join(ELEMENTS[z-1] for z in el[::-1]),' '.join(map(str,count[::-1])),'Direct',*map(fmt,X)]
    return [*np.r_[L,ang].tolist(),'\\n'.join(lines)+'\\n']
def batch(C,P):
    rows,votes,grid=generate_batch(C,P)
    for c,p,r,v in zip(C,P,rows,votes):
        A=np.array([[float("%.12f"%x) for x in row] for row in cell(c,p,r,v,grid)]);Z,X,source=sites(c,p,A)
        yield output(A,Z,X)+[source]

def main():
    import time,hashlib
    parser=argparse.ArgumentParser()
    parser.add_argument('prompts');parser.add_argument('folder',type=Path)
    parser.add_argument('--expected',type=int,default=8152)
    args=parser.parse_args()
    rows=json.loads(Path(args.prompts).read_text())
    if len(rows)!=args.expected or len(set(r['id'] for r in rows))!=len(rows):raise ValueError('Count or IDs')
    if any(set(r)-{'input','id','instruction'} for r in rows):raise ValueError('Prompts only')
    root=args.folder;root.mkdir(exist_ok=True)
    cache=root/'private_progress';cache.mkdir(exist_ok=True)
    digest=hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob('*')):
        if f.suffix in ('.py','.npz'):digest.update(f.read_bytes())
    start=time.monotonic();results=[]
    for i in range(0,len(rows),16):
        b=rows[i:i+16]
        token=hashlib.sha256(digest.digest()+json.dumps(b).encode()).hexdigest()
        dest=cache/(token+'.json')
        if dest.exists():y=json.loads(dest.read_text())
        else:
            C,P=map(np.stack,zip(*(parse(r['input']) for r in b)))
            y=list(batch(C,P))
            encoded=json.dumps(y,allow_nan=False)
            with dest.open('x') as f:f.write(encoded)
        assert len(y)==len(b)
        results+=y
        if i%160==0:print(len(results),time.monotonic()-start,flush=True)
    with (root/'site_sources.json').open('x') as f:json.dump([row[-1] for row in results],f)
    results=[row[:-1] for row in results]
    for k,values in zip(['a','b','c','alpha','beta','gamma','structure'],zip(*results),strict=True):
        name='AI-AtomGen-diffract'+('-dft_3d-test-rmse' if k=='structure' else '_'+k+'-dft_3d-test-mae')+'.csv'
        buf=io.StringIO();w=csv.writer(buf);w.writerow(['id','target','prediction'])
        w.writerows((r['id'],'',v) for r,v in zip(rows,values,strict=True))
        with zipfile.ZipFile(root/(name+'.zip'),'x',zipfile.ZIP_DEFLATED) as z:z.writestr(name,buf.getvalue())
    print('completed',len(results),time.monotonic()-start)
if __name__=='__main__':main()
