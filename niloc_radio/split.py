"""Remove training records sharing raw wireless blocks or exact IMU excerpts."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
from niloc_motion import prepare, write, LOCAL
from niloc_source.walk import _read
from . import HERE, stamps, read

ORDER=('internal','selection','fit')
FILE=LOCAL/'radio-split.json'


def identity(site,k):
    with _read(site,k) as f:
        v=f['raw/wifi_values'][:]
        a=f['synced/acce'][:]
        t=f['synced/time'][:]
        if not (len(v) and np.isfinite(a).all() and np.isfinite(v).all()):
            raise ValueError('Empty or invalid data')
        # Align a one-second block to each whole second of the original device clock.
        # Ignore flat windows. Additional checks compare all same-clock samples
        # on recordings with a common original radio log.
        marks=t.searchsorted(np.arange(np.ceil(t[0]),np.floor(t[-1])))
        keys={sha256(a[j:j+200].tobytes()).digest() for j in marks
              if j+200<=len(a) and a[j:j+200].std(0).max()>.025}
        return sha256(v.tobytes()).digest(),keys,t,a


def overlap(t,a,u,b):
    lo=max(t[0],u[0])
    hi=min(t[-1],u[-1])
    if hi<=lo:
        return 0,0.
    idx=np.flatnonzero((t>=lo)&(t<=hi))
    j=u.searchsorted(t[idx])
    prev=(j-1).clip(0)
    j=np.where(abs(u[prev]-t[idx])<abs(u[j]-t[idx]),prev,j)
    identical=(abs(t[idx]-u[j])<.0001)&(abs(a[idx]-b[j]).max(axis=1)<1.e-7)
    return int(identical.sum()),round(float(hi-lo),3)


def decide(key,ids,part,registry):
    # Older partitions have priority. Never remove difficult evaluation rows.
    hits=[(p,g) for p,h,g in registry if p!=part and (key==h or bool(g&ids))]
    return 'exclude' if hits else 'keep'


def source():
    return stamps('split.py ../niloc_motion/__init__.py ../niloc_motion/split.json '
                '../niloc_source/walk.py ../niloc_source/acquire.py')


def main():
    old=prepare()
    registry=[]
    seen=defaultdict(list)
    output=defaultdict(list)
    shared=[]
    for part in ORDER:
        for row in old[part]:
            s,k,_=row
            h,ids,t,a=identity(s,k)
            if decide(h,ids,part,registry)=='exclude':
                if part!='fit':
                    raise ValueError('Overlap between selection and assessment')
                for p,u,b in seen[h]:
                    if p!=part:
                        n,d=overlap(t,a,u,b)
                        shared.append(dict(part=p,seconds=d,same_samples=n))
                continue
            registry.append((part,h,ids))
            seen[h].append((part,t,a))
            output[part].append(row)
    write(FILE,dict(output))
    write(HERE/'split.json',dict(source=source(),counts={p:len(output[p]) for p in ORDER},
          removed=len(old['fit'])-len(output['fit']),shared=shared,sha=sha256(FILE.read_bytes()).hexdigest()))
    print(read('split')['counts'],shared)


def groups():
    import json
    meta=read('split')
    if meta['source']!=source() or sha256(FILE.read_bytes()).hexdigest()!=meta['sha']:
        raise ValueError('Changed split')
    return json.loads(FILE.read_text('utf8'))


if __name__=='__main__':
    main()
