"""Training and reused development only. No radio, barometry or identity channels."""
from pathlib import Path
import io
import hashlib
import re
import zipfile
import numpy as np

from carry_pressure import experiment as prior
from vertical_modes import prepare as prep
from carry_pressure.experiment import require

HERE = Path(__file__).parent.resolve()
HZ = 4
WIDTH = 4
SPLITS = ('train','validation')


def bins(raw):
    """Finalized quarter-second bins. Drop the incomplete final bin, never pad gaps."""
    require(raw.ndim==2 and raw.shape[1]==4 and np.isfinite(raw).all(), 'Accelerometer only')
    if len(raw)<2:
        return np.empty((0,WIDTH))
    require(raw[0,0]>=0 and np.all(np.diff(raw[:,0])>=0),'Sensor order')
    ids = np.floor((raw[:,0]-raw[0,0])*HZ).astype(int)
    n = int(ids[-1])
    require(n<24*3600*HZ,'Unbounded acquisition')
    out = np.full((n,WIDTH),np.nan)
    if n==0:
        return out
    size = int(np.searchsorted(ids,n))
    a = np.linalg.norm(raw[:size,1:4],axis=1)
    ids = ids[:size]
    counts = np.bincount(ids,minlength=n)
    known = np.flatnonzero(counts)
    count = counts[known]
    first = np.cumsum(count)-count
    order = np.lexsort((a,ids))
    sorted_values = a[order]
    def quantile(frac):
        k = frac*(count-1)
        lo = np.floor(k).astype(int)
        hi = np.ceil(k).astype(int)
        return (lo+1-k)*sorted_values[first+lo]+(k-lo)*sorted_values[first+hi]
    out[known,0]=quantile(.50)
    out[known,1]=quantile(.90)-quantile(.10)
    out[known,2]=np.bincount(ids,weights=a,minlength=n)[known]/count
    out[known,3]=np.sqrt(np.maximum(0.,np.bincount(ids,weights=a*a,minlength=n)[known]/count
                                          -out[known,2]**2))
    return out


def order(part):
    require(part in SPLITS,'Forbidden split')
    groups=prior.assignment()
    with np.load(io.BytesIO(prior.original(part)),allow_pickle=False) as z:
        keys=list(zip(z['subject'],z['activity'],strict=True))
    require(len(set(keys))==len(keys)==sum(prior.COUNTS[part][1]) and
            all(groups.get(p)==part for p,_ in keys) and
            len({p for p,_ in keys})==prior.COUNTS[part][0],'Cohort')
    return keys


def selected(z,keys):
    # Preserve the previous phone tie-break before reading any values.
    units={k:[] for k in keys}
    for file in z.namelist():
        if not file.endswith('/Accelerometer.txt'):
            continue
        _,p,a,d,_=file.split('/')
        if (p,a) not in units or re.fullmatch('W[0-9]+',d.split('_')[0]):
            continue
        root=file.rsplit('/',1)[0]
        units[(p,a)].append((root+'/Barometer.txt' in z.NameToInfo,
                             root+'/Gyroscope.txt' in z.NameToInfo,root))
    require(all(units.values()),'Phone missing')
    return [max(units[k])[2]+'/Accelerometer.txt' for k in keys]


def fingerprint(x,boundary,token):
    d=hashlib.sha256(token.encode('ascii'))
    d.update(np.asarray(boundary,dtype='<i8').tobytes())
    d.update(np.asarray(x,dtype='<f8').tobytes())
    return d.hexdigest()


def cache(part):
    keys=order(part)
    root=prep.CACHE.resolve()
    require(root.exists() and HERE.parent not in root.parents and root!=HERE.parent,'Private cache')
    path=root/('aicos-lift-magnitude-v1-'+part+'.npz')
    token=hashlib.sha256((Path(__file__).read_bytes().replace(b'\r\n',b'\n')+
         (prep.OFFICIAL+prior.INPUTS[part]).encode('ascii'))).hexdigest()
    if not path.exists():
        require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Unexpected archive')
        rows=[]
        with zipfile.ZipFile(prep.ARCHIVE) as z:
            for i,k in enumerate(selected(z,keys)):
                raw=prep.read_sensor(z,k,4)
                current=bins(raw)
                if i%100==0:
                    h=len(raw)//2
                    cut=bins(raw[:h])
                    np.testing.assert_allclose(current[:len(cut)],cut,atol=1.e-8,rtol=0,equal_nan=True)
                rows.append(current)
                if (i+1)%250==0:
                    print(part,'activities processed',i+1,flush=True)
        boundary=np.cumsum([0]+[len(r) for r in rows],dtype='i8')
        x=np.vstack(rows)
        with path.open('xb') as f:
            np.savez_compressed(f,x=x,boundary=boundary,digest=fingerprint(x,boundary,token))
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)=={'boundary','x','digest'},'Private arrays only')
        x,boundary,digest=f['x'],f['boundary'],str(f['digest'])
    require(boundary.shape==(len(keys)+1,) and boundary[0]==0 and boundary[-1]==len(x) and
            x.shape==(len(x),WIDTH) and np.all(np.diff(boundary)>=0) and
            fingerprint(x,boundary,token)==digest,'Input mismatch')
    x.setflags(write=False)
    return np.split(x,boundary[1:-1]),digest
