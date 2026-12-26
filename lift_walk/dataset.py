"""Read only the assigned SIMUL participant folders. Cache privately outside git."""
import hashlib,os,zipfile,sys
from pathlib import Path
import numpy as np
import pandas as pd
from lift_inertial import review,run,signals
from lift_inertial.signals import require

HERE=Path(__file__).resolve().parent
SHA='ee7eb4e89bf33a17cafb4268207b802773427493'
CACHE=Path(os.environ.get('JIHAGIL_SIMUL_DIR',str(Path(os.environ.get('LOCALAPPDATA',Path.home()))/'Jihagil'/'simul-archive'))).resolve()
ARCHIVE=CACHE/(SHA+'.zip')
UNITS=(5,3,4,6)
POSITIONS=('hand','leftFront','rightFront','backPocket')

def split(names):
    people=sorted(set(names),key=lambda x:hashlib.sha256(('lift-walk-v1/'+x).encode()).digest())
    require(len(people)==32,'Participant folders changed')
    return {p:('train' if k<20 else 'validation' if k<26 else 'sealed') for k,p in enumerate(people)}

def select(z,part):
    require(part in ('train','validation'),'Unrequested split')
    require(z.comment.decode()==SHA,'Unexpected release')
    files=sorted(n for n in z.namelist() if n.endswith('.csv') and '/data/by-person/' in n)
    people=split(n.split('/')[3] for n in files)
    require(len(set(files))==len(files),'Duplicate')
    return [(n.split('/')[3],n) for n in files if people[n.split('/')[3]]==part]

def events(clock,labels):
    require(len(clock)==len(labels) and np.isin(labels,[0,1,2,3,4,5]).all(),'Activity codes')
    cuts=np.r_[0,np.flatnonzero(np.diff(labels)!=0)+1,len(labels)]
    return [(float(clock[a]),float(clock[b]) if b<len(labels) else np.inf,1 if labels[a]==4 else -1)
            for a,b in zip(cuts,cuts[1:]) if labels[a] in (4,5)]

def fields():
    return ['Timestamp','Activity']+[f'{k}{a}_{i}' for i in UNITS for k in ('Accel','Gyro') for a in 'XYZ']

def frame(z,n):
    with z.open(n) as f:
        d=pd.read_csv(f,skipinitialspace=True,usecols=fields(),dtype='float64')
    return d[fields()].to_numpy()

def digest():
    with ARCHIVE.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

DIGEST='ae9e8e28c1bb57d425dd2d4728735729fb2f840bfc85822a68d7ee4a63145ef8'
def make(part,idx,z):
    seq=[]
    users=[]
    labels=[]
    for count,(who,n) in enumerate(idx):
        x=frame(z,n)
        require(np.isfinite(x).all() and np.allclose(np.diff(x[:,0]),1/80,atol=1e-7,rtol=0),'Samples')
        events(x[:,0],x[:,1])
        users.append(who)
        labels.append(x[:,1].astype('i1'))
        seq.append(np.linalg.norm(x[:,2:].reshape(len(x),4,2,3),axis=-1))
        if count%10==9:print(part,count+1,flush=True)
    sizes=np.cumsum([0]+list(map(len,seq)))
    return np.vstack(seq),np.concatenate(labels),sizes,np.asarray(users)

def load(part):
    require(part in ('train','validation'),'Sealed')
    require(CACHE!=HERE.parent and HERE.parent not in CACHE.parents,'Local only')
    require(digest()==DIGEST,'Release fingerprint')
    key=review.stamp(HERE/'dataset.py')
    saved=CACHE/(part+'-'+key[:14]+'.npz')
    with zipfile.ZipFile(ARCHIVE) as z:
        idx=select(z,part)
        if not saved.exists():
            x,y,b,w=make(part,idx,z)
            with saved.open('xb') as f:np.savez(f,x=x,y=y,b=b,w=w,tag=np.array(key))
    with np.load(saved,allow_pickle=False) as r:
        x,y,b,w=(r[i] for i in ('x','y','b','w'))
        require(str(r['tag'])==key and len(b)==len(w)+1 and b[0]==0 and b[-1]==len(x)==len(y),'Cache')
    require(tuple(w)==tuple(i for i,n in idx) and len(set(w))=={'train':20,'validation':6}[part],'Assignment')
    h=hashlib.sha256()
    for a in (x,y,b,w):h.update(a.tobytes())
    return [(w[i],x[lo:hi],y[lo:hi]) for i,(lo,hi) in enumerate(zip(b,b[1:]))],h.hexdigest()

if __name__=='__main__':
    rows,d=load('train')
    print('training recording count',len(rows))
    for label in (2,3,4,5):
        u=[(w,r-l) for w,_,y in rows for l,r in np.flatnonzero(np.diff(np.r_[False,y==label,False])).reshape(-1,2)]
        print('class, people, episodes, lengths sec',label,len(set(w for w,_ in u)),len(u),np.percentile([t/80 for _,t in u],[0,25,50,75,100]) if u else [])
    print('gyro',np.quantile(np.concatenate([x[:,:,1] for _,x,y in rows]),[.1,.5,.9,.99]))
