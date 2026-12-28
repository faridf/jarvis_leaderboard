import numpy as np,torch,re
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
prior=dict(np.load(Path(__file__).with_name('generator.npz'),allow_pickle=False))
Bs=[prior[str(i)] for i in range(128)]
MAX_INDEX = 5
WAVELENGTH = 1.54184

# unique hkl up to sign: first nonzero entry positive
_h = []
for h1 in range(-MAX_INDEX, MAX_INDEX + 1):
    for h2 in range(-MAX_INDEX, MAX_INDEX + 1):
        for h3 in range(-MAX_INDEX, MAX_INDEX + 1):
            if h1 == h2 == h3 == 0:
                continue
            v = (h1, h2, h3)
            for x in v:
                if x != 0:
                    if x > 0:
                        _h.append(v)
                    break
H_UNIQUE = np.array(_h, dtype=np.int64)  # (665,3)
# design matrix rows for h^T G h: [h1^2,h2^2,h3^2,2h1h2,2h1h3,2h2h3]
H_FEAT = np.stack([
    H_UNIQUE[:, 0] ** 2, H_UNIQUE[:, 1] ** 2, H_UNIQUE[:, 2] ** 2,
    2 * H_UNIQUE[:, 0] * H_UNIQUE[:, 1],
    2 * H_UNIQUE[:, 0] * H_UNIQUE[:, 2],
    2 * H_UNIQUE[:, 1] * H_UNIQUE[:, 2],
], axis=1).astype(np.float64)
HF=H_FEAT
def unique_rows(B):
    C=np.einsum('ij,jk->ik',HF,B)
    key=np.round(C,7)
    Cu,inv=np.unique(key,axis=0,return_inverse=True)
    return Cu,inv

def pd_sym6(g):
    a,b,c,e,f,h=g[...,0],g[...,1],g[...,2],g[...,3],g[...,4],g[...,5]
    det=a*(b*c-h*h)-e*(e*c-h*f)+f*(e*h-b*f)
    return (a>1e-7)&(a*b-e*e>1e-10)&(det>1e-10)

def refine_batch_candidates(Cu, c_arr, q, n_iter=12, huber=0.0006):
    # c_arr M,d -> return c_ref M,d, maxq M, medq M
    M,d=c_arr.shape; C=Cu  # Q,d; predictions unique rows enough
    n=len(q); c=c_arr.copy()
    y2=q*q
    for it in range(n_iter):
        Q2=np.einsum('ij,kj->ik',C,c) # Q,M
        qp=np.sqrt(np.maximum(Q2,1e-12))
        # distance to peaks: (n,Q,M) too big maybe; loop peaks
        best=np.zeros((n,M),dtype=np.int16); db=np.zeros((n,M))
        for j in range(n):
           dist=np.abs(qp-q[j]); bj=dist.argmin(0); best[j]=bj; db[j]=dist[bj,np.arange(M)]
        # weights huber
        w=np.where(db<=huber,1.0,huber/np.maximum(db,1e-9))
        wq=w*(4*q[:,None]**2) # n,M
        # design rows for each candidate: C[best] shape n,M,d
        X=C[best] # n,M,d
        XtW=np.einsum('nmd,nm->mdn',X,wq) # M,d,n? careful -> M,d,n
        A=np.einsum('mdn,nme->mde',XtW,X) # M,d,d
        b=np.einsum('mdn,nm->md',XtW,y2[:,None] if False else np.broadcast_to(y2[:,None],(n,M)))
        # fix b: sum_n X[n,m,d]*wq[n,m]*y2[n]
        b=np.einsum('nmd,nm,n->md',X,wq,y2)
        A+=1e-14*np.eye(d)[None]
        try: cn=np.linalg.solve(A,b[...,None])[...,0]
        except Exception:
            cn=c.copy()
            for m in range(M):
                try: cn[m]=np.linalg.solve(A[m],b[m])
                except Exception: pass
        ok=np.all(np.isfinite(cn),axis=1); cn=np.where(ok[:,None],cn,c)
        step=np.max(np.abs(cn-c),axis=1); c=cn
        if np.max(step)<1e-10: break
    Q2=np.einsum('ij,kj->ik',C,c); qp=np.sqrt(np.maximum(Q2,1e-12)); mx=np.zeros(M); med=np.zeros(M)
    for j in range(n):
        dist=np.abs(qp-q[j]); db=dist.min(0); mx=np.maximum(mx,db); med+=db/n
    return c,mx,med

ELEMENTS = ['H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S','Cl','Ar','K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga','Ge','As','Se','Br','Kr','Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn','Sb','Te','I','Xe','Cs','Ba','La','Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu','Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg','Tl','Pb','Bi','Po','At','Rn','Fr','Ra','Ac','Th','Pa','U','Np','Pu','Am','Cm','Bk','Cf','Es','Fm','Md','No','Lr','Rf','Db','Sg','Bh','Hs','Mt','Ds','Rg','Cn','Nh','Fl','Mc','Lv','Ts','Og']

def parse(text):
    formula, data=text.splitlines()[:2]
    formula=formula.split(':',1)[1].strip().rstrip('.')
    tokens=re.findall(r'([A-Z][a-z]?)([0-9]*)',formula)
    if not tokens or ''.join(a+b for a,b in tokens)!=formula:raise ValueError(formula)
    c=np.zeros(118,dtype='f4')
    for el,v in tokens:c[ELEMENTS.index(el)]+=int(v or 1)
    pairs=re.findall(r'([0-9.]+)°\(([0-9.]+)\)',data)
    if not 1<=len(pairs)<=20 or not c.sum():raise ValueError('Expected formula and 1-20 peaks')
    p=np.zeros((20,2),dtype='f4');p[:len(pairs)]=np.asarray(pairs,float)
    if not np.isfinite(p).all() or np.any(p[:len(pairs),0]<=0):raise ValueError('Invalid peaks')
    return c,p

@torch.inference_mode()
def generate_batch(counts,peaks):
    N=len(counts)
    npeaks=(peaks[:,:,0]>0).sum(1)
    pk = np.zeros((N, 20, 10), dtype=np.float32)
    for i in range(N):
        n = int(npeaks[i])
        tt = peaks[i, :n, 0].astype(np.float64)
        ii = peaks[i, :n, 1].astype(np.float64)
        th = np.radians(tt / 2)
        q = 2 * np.sin(th) / 1.54184
        q2 = q * q
        gap_prev = np.concatenate([[0], np.diff(tt)]) / 10.0
        gap_next = np.concatenate([np.diff(tt), [0]]) / 10.0
        irank = np.argsort(np.argsort(-ii)) / 20.0
        pk[i, :n, 0] = tt / 90.0
        pk[i, :n, 1] = ii
        pk[i, :n, 2] = q * 2.0
        pk[i, :n, 3] = q2 * 4.0
        pk[i, :n, 4] = np.log(q2 + 1e-6) / 5.0
        pk[i, :n, 5] = 1.0
        pk[i, :n, 6] = np.arange(n) / 20.0
        pk[i, :n, 7] = gap_prev
        pk[i, :n, 8] = gap_next
        pk[i, :n, 9] = irank
    tot = counts.sum(1, keepdims=True)
    form = np.concatenate([counts / np.maximum(tot, 1),
                           np.log1p(counts), np.log1p(tot)], axis=1).astype(np.float32)
    pk=torch.from_numpy(pk);form=torch.from_numpy(form)
    valid=pk[:,:,5]>0
    q=(pk[:,:,2]/2).clamp_min(.02)
    grid=torch.arange(256)*.0125+.4
    vgrid=torch.arange(144)*.05+1.8
    K=192
    offset=((q.log()+.4+2.5)/.0125).round().long().clamp(0,256)
    ratio=q[:,:,None]/q[:,None,:]
    freq=torch.tensor([.5,1.,2.,3.,4.,6.,8.,12.])
    t=2*torch.pi*ratio[:,:,:,None]*freq
    # Smooth relation features for low integer peak ratios, harmonic peaks, or q^2 coincidences.
    features=torch.cat([pk,ratio.log().clip(-3,3)*valid[:,None,:],(t.cos()*valid[:,None,:,None]).mean(2),
      (2*torch.pi*ratio.square()).cos()*valid[:,None,:]],2)
    del t
    class Net(nn.Module):
     def __init__(self):
      super().__init__()
      d=160
      self.form=nn.Sequential(nn.Linear(form.size(1),256),nn.SiLU(),nn.Dropout(.1),nn.Linear(256,d))
      self.pk=nn.Linear(features.size(2),d)
      self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,5,480,.1,activation='gelu',batch_first=True,norm_first=True),3,enable_nested_tensor=False)
      self.norm=nn.LayerNorm(d)
      self.hkl=nn.Linear(d,216)
      self.space=nn.Linear(d,128)
      self.dist=nn.Linear(d,512)
      self.attn=nn.Linear(d,1)
      self.volume=nn.Linear(d,144)
      self.a=nn.Sequential(nn.Linear(d,256),nn.SiLU(),nn.Linear(256,256))
      self.expert=nn.Embedding(128,256)
      self.factor=nn.Linear(d,256)
     def forward(self,b):
      v=valid[b];u=torch.cat([self.form(form[b])[:,None],self.pk(features[b])],1)
      z=self.norm(self.enc(u,src_key_padding_mask=~torch.cat([torch.ones_like(v[:,:1]),v],1)))
      ctx=z[:,0];h=z[:,1:]
      sp=self.space(ctx)
      w=self.attn(h).squeeze(2).masked_fill(~v,-1e4).softmax(1)
      votes=self.dist(h).gather(2,offset[b,:,None]+torch.arange(256))
      base=self.a(ctx)+(w[:,:,None]*votes).sum(1)
      return base,self.factor(ctx),sp,self.volume(ctx),self.hkl(h)
     def conditional(self,base,fac,ids):
      return base+self.expert(ids)*fac
     def infer(self,b):
      base,fac,sp,vol,h=self(b)
      mass,si=sp.softmax(1).topk(12,1)
      prob=self.conditional(base[:,None],fac[:,None],si).softmax(2)
      p=(mass[:,:,None]*prob).sum(1)
      return p/p.sum(1,keepdim=True),sp.softmax(1),vol.softmax(1),h.softmax(2)
    model=Net()
    class Decode(nn.Module):
     def __init__(self):
      super().__init__()
      self.sp=nn.Embedding(128,128)
      self.c=nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Dropout(.15))
      self.p=nn.Linear(170,128)
      self.a=nn.Sequential(nn.Linear(256,256),nn.SiLU(),nn.Dropout(.15),nn.Linear(256,432))
      self.mix=nn.Sequential(nn.Linear(256,256),nn.SiLU(),nn.Linear(256,256))
      self.h=nn.Sequential(nn.SiLU(),nn.Dropout(.1),nn.Linear(128,K+1))
     def forward(self,b,t):
      h=x[b].float()
      ctx=torch.cat([self.c(h[:,0]),self.sp(t)],1)
      scale,bias=self.mix(ctx).chunk(2,dim=1)
      u=self.p(torch.cat([h[:,1:],pk[b]],2))
      return self.h(u*(1+scale[:,None])+bias[:,None]),self.a(ctx).view(-1,3,144)
    net=Decode();

    for prefix,module in [('joint',model),('cond',net)]:
     module.load_state_dict({key:torch.from_numpy(prior[prefix+key]) for key in module.state_dict()})
    net.eval();model.eval()
    hidden=[]
    hook=model.norm.register_forward_hook(lambda m,i,o:hidden.append(o.half()))
    with torch.no_grad():
     p,sp,vol,hkl=[torch.cat(a) for a in zip(*(model.infer(b) for b in torch.arange(N).split(192)))]
     hook.remove()
     x=torch.cat(hidden)
     si=np.argsort(-sp.numpy(),axis=1)[:,:12].copy()
     probs=[];geom=[]
     for b in torch.arange(N).split(24):
      h,a=net(b.repeat_interleave(12),torch.tensor(si[b.numpy()].reshape(-1)))
      probs.append(h.softmax(-1)[:,:,:K].half().numpy().reshape(len(b),12,20,K))
      geom.append(a.softmax(-1).half().numpy().reshape(len(b),12,3,144))

    cond=dict(si=si,hkl=np.vstack(probs),geom=np.vstack(geom),codes=prior['codes'],grid=np.linspace(.4,3.6,144))
    prob=hkl.half().float().numpy();space=sp.numpy();votes=p.numpy();grid=grid.numpy();vgrid=vgrid.numpy();vpost=vol.numpy()
    counts=counts.astype(float)
    code=abs(H_UNIQUE)@np.array([36,6,1])
    conf=np.bincount(code)[code]
    pool=[unique_rows(B) for B in Bs[:200]]
    def generate(b):
     rng=np.random.default_rng(127)
     tt=peaks[b,:,0];tt=tt[tt>0];n=len(tt)
     q=2*np.sin(np.deg2rad(tt.astype(float)/2))/1.54184
     priorh=prob[b,:n][:,code]/conf
     S=counts[b].sum()
     mu=np.r_[counts[b]/S,1.]@prior['w']
     rows=[]
     for position,si in enumerate(cond["si"][b]):
      B=Bs[si];d=B.shape[1];cu,inv=pool[si]
      if d>n or (space[b,si]<.0005 and len(rows)):continue
      agg=np.array([np.bincount(inv,weights=p,minlength=len(cu)) for p in priorh])
      neural=cond['hkl'][b,position,:n].astype(float)
      cond_mass=np.array([np.bincount(inv[cond['codes']],weights=p,minlength=len(cu)) for p in neural])
      agg=.25*agg+.75*cond_mass
      agg/=agg.sum(1,keepdims=True).clip(1e-10)
      if d==1:
       c=(q[:,None]**2/cu[None,:,0]).reshape(-1,1)
      else:
       draws={2:450,3:1400,4:3000,6:15000}[d]
       best=np.argsort(-agg,axis=1)[:,:14]
       w=np.take_along_axis(agg,best,1)**.82
       cdf=w.cumsum(1);cdf/=np.maximum(cdf[:,-1:],1e-15)
       picks=np.argpartition(rng.exponential(size=(draws,n))/(.03+w[:,:2].sum(1)),d-1,axis=1)[:,:d]
       ranks=(cdf[picks]<rng.random((draws,d,1))).sum(2).clip(max=best.shape[1]-1)
       X=cu[best[picks,ranks]]
       ok=abs(np.linalg.det(X))>1e-7
       c=np.linalg.solve(X[ok],(q[picks[ok]]**2)[...,None])[...,0]
      c=c[pd_sym6(np.einsum('ij,kj->ik',c,B))]
      if not len(c):continue
      c=c[np.unique(c.round(6),axis=0,return_index=True)[1]]
      # Discard unphysical lengths and volumes before peak matching.
      def direct(c):
       g=np.einsum('ij,kj->ik',c,B)
       G=g[:,[0,3,4,3,1,5,4,5,2]].reshape(-1,3,3)
       ok=np.linalg.eigvalsh(G)[:,0]>1e-7; G[~ok]=np.eye(3); return np.linalg.inv(G),ok/np.sqrt(np.linalg.det(G))
      H,V=direct(c);L2=H.diagonal(axis1=1,axis2=2)
      c=c[(V>S*2)&(V<S*1500)&(L2.min(1)>2)&(L2.max(1)<3600)]
      if not len(c):continue
      def score(c):
       Q=np.sqrt(np.maximum(np.einsum('ij,kj->ik',c,cu),0))
       sc=np.zeros(len(c));mx=np.zeros(len(c))
       for j in range(n):
        delta=abs(Q-q[j])
        mass=np.einsum('ij,j->i',delta<.0015,agg[j])
        dm=delta.min(1)
        sc+=np.log(mass+1e-8)-np.minimum(dm/.0015,4)
        mx=np.maximum(mx,dm)
       return sc,mx
      sc,mx=score(c);keep=np.argsort(-(sc-1000*mx))[:14]
      c,_,_=refine_batch_candidates(cu,c[keep],q,n_iter=7)
      c=c[pd_sym6(np.einsum('ij,kj->ik',c,B))]
      if not len(c):continue
      H,V=direct(c);l=np.sqrt(H.diagonal(axis1=1,axis2=2))
      sc,mx=score(c)
      ks=np.arange(1,13)
      vol=np.logaddexp.reduce(np.log(prior['kp'][ks]+1e-10)-.5*((np.log(V[:,None].clip(1e-10)/(S*ks))-mu)/prior['sigma'])**2,1)
      a=np.interp(np.log(l[:,0]),grid,np.log(votes[b]+1e-10))
      lp=np.interp(np.log(V.clip(1e-10)),vgrid,np.log(vpost[b]+1e-9))
      geom=cond['geom'][b,position].astype(float)
      shape=sum(np.interp(np.log(l[:,j]),cond['grid'],np.log(geom[j]+1e-8)) for j in range(3))
      vol=.5*vol+lp+.35*shape
      for j in range(len(c)):
       if V[j]<=0 or l[j].min()<1.3 or l[j].max()>60:continue
       rows.append([*l[j],si,d,np.log(space[b,si]+1e-15),sc[j]/n,mx[j],vol[j],a[j],*H[j][np.triu_indices(3)]])
     return b,np.array(rows)

    return [generate(b)[1] for b in range(N)],votes,grid
