"""Independent audit of seven DiffractGPT ZIPs, never reads targets."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import csv,io,re,json,zipfile,math,argparse,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from jarvis.io.vasp.inputs import Poscar
from pymatgen.core import Structure
KEYS=('a','b','c','alpha','beta','gamma','structure')
def name(k):
 return 'AI-AtomGen-diffract'+('-dft_3d-test-rmse' if k=='structure' else '_'+k+'-dft_3d-test-mae')+'.csv'
def need(ok,msg):
 if not ok:raise ValueError(msg)
def readzip(path,k,ids):
 with zipfile.ZipFile(path) as z:
  need(z.namelist()==[name(k)] and z.infolist()[0].file_size<64000000,'ZIP member')
  with z.open(name(k)) as f:
   rd=csv.reader(io.TextIOWrapper(f,encoding='utf8'))
   need(next(rd,None)==['id','target','prediction'],'header')
   for key,row in zip(ids,rd,strict=True):
    need(len(row)==3 and row[:2]==[key,''],'order, ID or nonblank target')
    yield row[2]
def check_one(formula,pos,values):
 t=pos.replace('\\n','\n').strip()+'\n'
 lines=t.splitlines()
 need(len(lines)>=9 and lines[7].strip().lower().startswith('d'),'direct POSCAR required')
 nums=list(map(int,lines[6].split()))
 need(len(nums)==len(lines[5].split()) and min(nums)>0 and sum(nums)<=20 and len(lines)==8+sum(nums),'site count')
 need(float(lines[1])>0,'scale')
 j=Poscar.from_string(t).atoms
 s=Structure.from_str(t,fmt='poscar')
 need(len(s)==j.num_atoms==sum(nums) and list(j.elements)==[site.specie.symbol for site in s],'parser disagreement')
 A=s.lattice.matrix;xyz=s.frac_coords
 need(np.isfinite(A).all() and np.linalg.det(A)>1e-7 and np.isfinite(xyz).all(),'invalid geometry')
 need(np.allclose(A,j.lattice_mat,rtol=0,atol=1e-7) and np.allclose(xyz,j.frac_coords,atol=1e-7,rtol=0),'coordinate disagreement')
 need(np.linalg.svd(A,compute_uv=False).min()>.05 and abs(A).max()<200,'unsafe cell for distance check')
 c=Counter()
 tok=re.findall(r'([A-Z][a-z]?)([0-9]*)',formula)
 need(''.join(a+b for a,b in tok)==formula and tok,'formula')
 for a,b in tok:c[a]+=int(b or '1')
 species=Counter(j.elements)
 def reduced(d):
  g=math.gcd(*d.values());return {k:v//g for k,v in d.items()}
 need(reduced(c)==reduced(species),'composition mismatch')
 l=np.linalg.norm(A,axis=1); u=A/l[:,None]
 angles=np.rad2deg(np.arccos(np.clip(np.sum(u[[1,0,0]]*u[[2,2,1]],axis=1),-1,1)))
 delta=abs(np.r_[l,angles]-np.asarray(values,float))
 need(np.isfinite(delta).all() and (delta[:3]<=2e-5).all() and (delta[3:]<=2e-4).all(),'scalar and POSCAR disagree')
 # Includes translated images of the same atom. Flag close contacts, reject coincident sites.
 dist=s.get_neighbor_list(.75,exclude_self=False)
 mask=(dist[0]!=dist[1])|np.any(dist[2]!=0,axis=1)
 near=dist[3][mask]
 need(not len(near) or near.min()>1e-5,'coincident periodic sites')
 return s,delta,bool(len(near))
def audit(rows,folder,n=8152):
 need(n>0 and len(rows)==n and all(set(r)<={'id','input','instruction'} for r in rows),'prompt-only count/schema')
 ids=[r['id'] for r in rows]
 need(len(set(ids))==n and all(isinstance(i,str) and i.strip() for i in ids),'IDs')
 paths=[folder/(name(k)+'.zip') for k in KEYS]
 streams=[readzip(p,k,ids) for p,k in zip(paths,KEYS)]
 close=0;maxerr=np.zeros(6);unique=set();sites=0
 for i,(r,*v) in enumerate(zip(rows,*streams,strict=True)):
  try:
   f=re.search(r'formula is:\s*([A-Za-z0-9]+)\.',r['input']).group(1)
   s,delta,warn=check_one(f,v[-1],v[:6])
   maxerr=np.maximum(maxerr,delta);close+=warn;sites+=len(s)
   unique.add(hashlib.sha256('\n'.join(v[-1].replace('\\n','\n').splitlines()[1:]).encode()).digest())
  except Exception as e:raise ValueError(f'row {i}: {e}') from e
 need(n==1 or len(unique)>1,'constant structure')
 return dict(rows=n,sites=sites,unique_poscars=len(unique),contacts_below_0_75A=close,max_abs_difference=dict(zip(KEYS,maxerr.tolist())),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('prompts',type=Path);p.add_argument('folder',type=Path);p.add_argument('--expected',type=int,default=8152);a=p.parse_args()
 print(json.dumps(audit(json.loads(a.prompts.read_text()),a.folder,a.expected),indent=2))
