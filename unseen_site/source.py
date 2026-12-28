"""Private sensor-only views. No site priors, saved PDR or derived motion caches."""
from pathlib import Path
from hashlib import sha256
import json, os, zipfile
import numpy as np
from scipy.signal import lfilter
from heldout_sources.ipin2017 import building_of, split_members, PACKAGE
from tracking import motion,attitude

HERE=Path(__file__).resolve().parent
RAW=Path(os.getenv('JIHAGIL_DATA',HERE.parents[1]/'station-guide/research/tracking-95-cache'))
CACHE=Path(os.environ['LOCALAPPDATA'])/'Jihagil'/'unseen-site-dec28a'
TRAIN={'2018':22,'2022':89,'2025':72}
VAL={'2019':9}
EVAL={'CAR':3,'UJITI':2,'UJIUB':4}
def check(x,msg):
    if not x: raise ValueError(msg)
def files(group):
    check(group in (TRAIN,VAL,EVAL),'Unknown group')
    part='train' if group==TRAIN else 'validation'
    for site,n in group.items():
        yr='2017' if site in EVAL else site
        root=RAW/'heldout_sources' if yr in ('2017','2018') else RAW
        paths=[p for p in sorted((root/yr/part).glob(part+'-???.npz'))
               if yr!='2017' or building_of(p.stem)==site]
        check(len(paths)==n,'Missing source files '+site)
        for f in paths: yield site,f
def label(f):
    with np.load(f,allow_pickle=False) as z:return z['POSI']
def path(s,f):
    return CACHE/(s+'-'+f.name)
def save_json(f,d):
    text=json.dumps(d,sort_keys=True,allow_nan=False,indent=2)+'\n'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==d,'Would change locked file '+f.name)
    else:
        with f.open('x',encoding='utf8',newline='\n') as out:out.write(text)
def raw17(f):
    # Only this development walk's sensor observations, never the 2017 training walks.
    with zipfile.ZipFile(RAW/'heldout_sources'/(PACKAGE+'.zip')) as z:
        name=split_members(z.namelist())['validation'][int(f.stem.split('-')[1])]
        return z.read(name)
def smooth(x,a):
    return lfilter([a],[1.,a-1],x,axis=0)
def direction(a,t,turn,acc,mag):
    grid=t[:,None]+np.arange(-24,1)*.02
    if len(a):
        q,good=motion.at(a,grid,.16)
        x,y,z=q.transpose(2,0,1)
        w=np.sqrt(np.maximum(0.,1-x*x-y*y-z*z))
        top=(2*(x*y-w*z)+1j*(1-2*(x*x+z*z)))*good
    else:
        av,ok=motion.at(acc,grid,.16)
        mv,mok=motion.at(mag,grid,.24)
        unit=lambda v:v/np.maximum(.0001,np.linalg.norm(v,axis=-1,keepdims=True))
        u=unit(smooth(av.mean(1),.7))
        east=unit(np.cross(mv.mean(1),u))
        north=np.cross(u,east)
        top=(east[:,1]+1j*north[:,1])[:,None]*(ok&mok)
    phi=turn.cumsum()
    phase=np.mean(top*np.exp(-1j*(phi[:,None]+turn[:,None]*np.arange(-24,1)/25)),axis=1)
    return phase,phi

def features(raw,a,mag,start):
    # Encoder is purely mathematical. Missing gyro leaves the acceleration features active.
    acc=raw['ACCE']
    has=len(raw['GYRO'])>0
    if not has:raw=dict(raw,GYRO=np.c_[acc[:,0],np.zeros_like(acc[:,1:])])
    o=motion.encode(raw,start[0])
    t=o['t']
    turn=attitude.propagate(raw,start[0],t) if has else np.zeros(len(t))
    phase,phi=direction(a,t,turn,acc,mag)
    # Only accelerometer-based statistics for the gait branch, also for gyro dropouts.
    cols=[j+b for b in (0,43) for j in [0,1,2,7,8,9,14,15,16,21,22,23,*range(28,43)]]
    x=o['X'][:,cols]
    energy=x[:,3]
    return dict(t=t,x=x.astype('f'),energy=energy,turn=turn,phase=phase,phi=phi,
                valid=o['valid'],p=o['p'],start=start,hasgyro=np.array(has))

def make(s,f):
    with np.load(f,allow_pickle=False) as z:
        r={k:z[k] for k in ('ACCE','PRES','GYRO','GNSS')}
        start=z['POSI'][0].copy()
        if 'AHRS' in z.files:a=z['AHRS']
        else:
            with np.load(f.parent.parent/'ahrs'/f.name) as ar:a=ar['a']
    mag=None
    if not len(a) and s in EVAL:
        from magnetic_backup.sensors import parse
        mag=parse(raw17(f))[0]
    if mag is None:mag=np.empty((0,4))
    return features(r,a,mag,start)

def build(group):
    CACHE.mkdir(exist_ok=True,parents=True)
    rev=sha256(Path(__file__).read_bytes()).hexdigest()
    n=0
    for site,f in files(group):
        dest=path(site,f)
        if dest.exists():
            with np.load(dest) as w:check(str(w['rev'])==rev,'Stale cache')
        else:
            row=make(site,f)
            with dest.open('xb') as h:np.savez(h,rev=rev,**row)
        n+=1
        if n%25==0:print('views',n,flush=True)
    print('processed',list(group),n,flush=True)
def view(s,f):
    with np.load(path(s,f),allow_pickle=False) as z:
        check(str(z['rev'])==sha256(Path(__file__).read_bytes()).hexdigest(),'Stale code')
        return {k:z[k] for k in z.files if k!='rev'}

if __name__=='__main__':
    build(TRAIN)
    build(VAL)
