import numpy as np, itertools, spglib, os, torch
from torch import nn
from pathlib import Path
V=np.array([v for v in itertools.product(range(-3,4),repeat=3) if v>(0,0,0) and np.gcd.reduce(v)==1])
def reduce(H,eps=1e-5):
    """Niggli reduced metric; only invariants (length spectrum etc.) should be used downstream."""
    A=np.linalg.cholesky(H); out=np.empty_like(H)
    for i,a in enumerate(A):
        r=spglib.niggli_reduce(a,eps=eps); r=a if r is None else r; out[i]=r@r.T
    return out
def spectrum(R,k=16):
    """lengths of the k shortest primitive +-vectors and their integer coefficients in reduced basis"""
    l=np.sqrt(np.maximum(np.einsum('ki,bij,kj->bk',V.astype(float),R,V.astype(float)),0)); o=np.argsort(l,1,kind='stable')[:,:k]
    return np.take_along_axis(l,o,1),V[o]
KS=12; NV=36
h=np.indices((15,15,15)).reshape(3,-1).T-7; HK=h[len(h)//2+1:].astype(float)
HD=np.c_[HK**2,2*HK[:,0]*HK[:,1],2*HK[:,0]*HK[:,2],2*HK[:,1]*HK[:,2]]
def build(H,peaks,reduced=False):
    R=H if reduced else reduce(H); n=len(R); l,v=spectrum(R,NV)
    G=np.linalg.inv(R); g=G[:,[0,1,2,0,0,1],[0,1,2,1,2,2]]
    S=np.zeros((n,NV),int); L=np.full((n,KS),np.nan)
    for i in range(n):
        s=0; st=l[i,0];
        for j in range(NV):
            if l[i,j]-st>max(.012,.003*st): s+=1; st=l[i,j]
            S[i,j]=s
        s=np.minimum(S[i],KS); c=np.bincount(s,minlength=KS+1)[:KS]; m=np.bincount(s,l[i],minlength=KS+1)[:KS]
        L[i,c>0]=m[c>0]/c[c>0]
    mask=~np.isnan(L); S=np.minimum(S,KS)
    # symmetry-axis character of each vector: is v parallel to a short reciprocal vector? r=R v (fractional reciprocal coords)
    r=np.einsum('nij,nkj->nki',R,v.astype(float)); rn=r/np.abs(r).max(2,keepdims=True)
    res=np.stack([np.abs(rn*m-np.round(rn*m)).max(2) for m in (1,2,3,4)],2);
    good=res<.02; m=np.where(good.any(2),good.argmax(2)+1,0)
    axis=np.eye(5)[m]                                   # 0 = not an axis
    p=np.round(rn*np.maximum(m,1)[:,:,None]); N=np.abs((p*v).sum(2))*(m>0) # v.h for the plane normal: 1 primitive,2 centred
    vf=np.concatenate([axis,np.eye(7)[np.minimum(N,6).astype(int)]],2)
    F=np.zeros((n,KS+1,12)); cnt=np.zeros((n,KS+1)); ii=np.arange(n)[:,None]
    np.add.at(F,(ii,S),vf); np.add.at(cnt,(ii,S),1); F/=np.maximum(cnt,1)[:,:,None]
    P=np.zeros((n,KS+1,20,8),'f4')
    for s in range(0,n,128):
        b=np.arange(s,min(s+128,n)); q=np.sqrt(np.maximum(np.einsum('ij,kj->ik',g[b],HD),0)); tt=np.rad2deg(2*np.arcsin(np.minimum(q*.77092,1)))
        a_,j,k=np.where((np.abs(tt[:,None]-peaks[b,:,0,None])<.16)&(peaks[b,:,0,None]>0))
        w=np.exp(-.5*((tt[a_,k]-peaks[b[a_],j,0])/.05)**2)
        lay=np.abs(np.einsum('mi,mvi->mv',HK[k],v[b[a_]].astype(float))).astype(int)
        for t in range(NV): np.add.at(P,(b[a_],S[b[a_],t],j,np.minimum(lay[:,t],7)),w)
    P=P[:,:KS]; tot=P.sum(3,keepdims=True); P=P/(tot+.02)
    vol=np.sqrt(np.linalg.det(R)); u=np.where(mask,L,1.); s0=vol[:,None]**(1/3)
    order=np.arange(KS)[None]*np.ones((n,1)); prev=np.c_[u[:,:1],u[:,:-1]]; nxt=np.c_[u[:,1:],u[:,-1:]]
    T=np.concatenate([np.stack([np.log(u),np.log(u/s0),np.log(u/u[:,:1]),np.log(u/prev),np.log(np.maximum(nxt,u)/u),np.exp(-30*np.log(u/prev)),cnt[:,:KS]/6,order/12],2),F[:,:KS]],2)
    # Selling-type sorted scalar invariants of the reduced metric
    d=np.sqrt(R.diagonal(axis1=1,axis2=2)); c=np.abs(R[:,[0,0,1],[1,2,2]]/(d[:,[0,0,1]]*d[:,[1,2,2]]))
    glob=np.c_[np.log(d),np.log(vol),c,np.exp(-100*c),np.exp(-100*np.abs(c-.5)),np.log(d[:,1:]/d[:,:-1])]
    return dict(L=np.where(mask,L,1e3).astype('f4'),mask=mask,T=(T*mask[:,:,None]).astype('f4'),P=(P*255).astype('u1'),glob=glob.astype('f4'),vol=vol)

class Net(nn.Module):
    def __init__(s,nt,ng,nf,d=int(__import__('os').environ.get('WID','96')),drop=float(__import__('os').environ.get('DROP','.12')),sg=231,rich=False,prog=False,npk=5,chem=False):
        super().__init__()
        s.cell=nn.Sequential(nn.Linear(8+npk,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        s.tok=nn.Linear(nt+96,d); s.g=nn.Sequential(nn.Linear(ng+nf+20*npk,256),nn.SiLU(),nn.Dropout(drop),nn.Linear(256,d))
        s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,2*d,drop,activation='gelu',batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        s.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,64),nn.SiLU(),nn.Linear(64,1)); s.sg=nn.Linear(d,sg)
        if rich: s.mk=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,96),nn.SiLU(),nn.Linear(96,24)); s.bc=nn.Linear(d,2); s.na=nn.Linear(d,21)
        if prog: s.sw=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1))
        if chem: s.ez=nn.Embedding(119,d); s.eg=nn.Embedding(19,d); s.er=nn.Embedding(10,d); s.en=nn.Linear(3,d); nn.init.normal_(s.ez.weight,std=.02)
        s.rich=rich; s.prog=prog; s.chem=chem
    def forward(s,T,P,mask,G,F,pk,E=None):
        v=pk[:,:,3:4]; x=torch.cat([P,pk[:,None].expand(-1,P.shape[1],-1,-1)],3); h=s.cell(x)*v[:,None]
        w=pk[:,None,:,1:2]; mean=h.sum(2)/v.sum(1)[:,None].clamp_min(1); wm=(h*w).sum(2)/w.sum(2).clamp_min(.1)
        c=s.g(torch.cat([G,F,pk.flatten(1)],1))
        z=torch.cat([c[:,None],s.tok(torch.cat([T,mean,wm],2))+c[:,None]],1)
        km=torch.cat([torch.ones_like(mask[:,:1]),mask],1)
        if s.chem:   # one token per element: hidden identity 25% of the time in training, family (group, row) always visible
            Z=E[:,:,0].long(); pr=Z>0; keep=(torch.rand(Z.shape)>.25) if s.training else torch.ones_like(pr)
            n=E[:,:,3]; fr=n/n.sum(1,keepdim=True); et=s.ez(Z)*keep[:,:,None]+s.eg(E[:,:,1].long())+s.er(E[:,:,2].long())+s.en(torch.stack([fr,n.log1p(),(n==n.amax(1,keepdim=True)).float()],2))
            z=torch.cat([z,et+c[:,None]],1); km=torch.cat([km,pr],1)
        z=s.enc(z,src_key_padding_mask=~km)[:,:1+mask.shape[1]]
        if s.rich: s.mkl=s.mk(z[:,0]); s.aux=(s.bc(z[:,1:]).masked_fill(~mask[:,:,None],-1e4),s.na(z[:,0]))
        if s.prog: s.swl=s.sw(z[:,0]).squeeze(1)
        return s.out(z[:,1:]).squeeze(2).masked_fill(~mask,-1e4),s.sg(z[:,0])
def pkfeat(pk):
    q=2*np.sin(np.deg2rad(pk[:,:,0]/2))/1.54184; I=pk[:,:,1]
    return np.stack([q,I,np.log(I+.02)/4,(pk[:,:,0]>0)*1.,np.sqrt(I)],2).astype('f4')
class Per(nn.Module):
    def __init__(s, n, k=24, d=8, sig=1.):
        super().__init__(); s.c = nn.Parameter(torch.randn(n, k) * sig); s.w = nn.Parameter(torch.randn(n, 2 * k, d) / (2 * k) ** .5); s.b = nn.Parameter(torch.zeros(n, d))
    def forward(s, x): z = 2 * torch.pi * x[..., None] * s.c; return torch.relu(torch.einsum('...nk,nkd->...nd', torch.cat([z.cos(), z.sin()], -1), s.w) + s.b).flatten(-2)
class NetP(nn.Module):
    def __init__(s, nt, ng, nf, npk=5, **q):
        super().__init__(); sg = float(os.environ.get('SIG', '1')); s.pt = Per(8, sig=sg); s.pg = Per(ng, sig=sg * .3); s.pk = Per(40, d=4, sig=sg * 3); s.core = Net(nt + 64, ng + 8 * ng + 160, nf, npk=npk, **q)
    def forward(s, T, P, M, G, F, K):
        o = s.core(torch.cat([T, s.pt(T[:, :, :8]) * M[:, :, None]], 2), P, M, torch.cat([G, s.pg(G), s.pk(K[:, :, :2].flatten(1))], 1), F, K); s.aux = s.core.aux; return o

@torch.inference_mode()
def score(metrics,counts,peaks):
    """N direct Gram matrices, 118 element counts per formula, 20 angle/intensity pairs."""
    f=build(np.asarray(metrics,float),peaks)
    count=counts.sum(1,keepdims=True)
    if np.any(count<=0):raise ValueError('Empty formula')
    form=np.c_[counts/count,np.log1p(counts),np.log1p(count)].astype('f4')
    scores=[]
    for name in 'basis_mark101 basis_rich102 basis_rich103 basis_rich104 xfits10full xfits11full xfits12full xfits13full'.split():
        with np.load(Path(__file__).with_name(name+'.npz'),allow_pickle=False) as archive:
            state=dict(archive)
        G=((f['glob']-state.pop('gm'))/state.pop('gs')).astype('f4')
        F=((form-state.pop('mu'))/state.pop('sd')).clip(-5,5).astype('f4')
        periodic='core.tok.weight' in state
        d=state['core.tok.weight' if periodic else 'tok.weight'].shape[0]
        net=(NetP if periodic else Net)(f['T'].shape[2],G.shape[1],F.shape[1],d=d,rich=True)
        keys=net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=False)
        if keys.unexpected_keys or any(not k.startswith('mk.') for k in keys.missing_keys):raise ValueError(keys)
        net.eval()
        args=[torch.from_numpy(x) for x in (f['T'],f['P'].astype('f4')/255,f['mask'],G,F,pkfeat(peaks))]
        scores.append(net(*args)[0].softmax(1).numpy())
    return f['L'],np.mean(scores,axis=0,dtype=float)

if __name__=='__main__':
    torch.set_num_threads(1)
    C=np.zeros((2,118)); C[:,13]=1
    P=np.zeros((2,20,2)); P[:,:3]=[[25,1],[36,.3],[53,.25]]
    R=np.array([np.diag([16.,25.,36.]),np.diag([25.,25.,25.])])
    L,W=score(R,C,P)
    np.testing.assert_allclose(W.sum(1),1,atol=1e-6)
    np.testing.assert_allclose(W[0],score(R[:1],C[:1],P[:1])[1][0],atol=1e-5)
    print('Synthetic basis smoke test passed',L[np.arange(2),W.argmax(1)])
