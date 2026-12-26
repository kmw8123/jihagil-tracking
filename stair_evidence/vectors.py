"""SIMUL raw triads, read only in the split selected before lift_walk. No magnetometer or quaternions."""
import hashlib,zipfile
from pathlib import Path
import numpy as np
from lift_walk import dataset as raw
from lift_walk.dataset import require,review,run,POSITIONS

HERE=Path(__file__).resolve().parent
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()

def signals(part):
    require(part in ('train','validation'),'Sealed')
    ref=review.read(raw.HERE/('freeze.json' if part=='train' else 'validation.json'))
    rows,key=raw.load(part)
    require(key==ref['data'],'Changed split')
    token=review.stamp(HERE/'vectors.py')
    saved=raw.CACHE/(part+'-axes-'+token[:12]+'.npz')
    if not saved.exists():
        axes=np.empty((sum(len(y) for _,x,y in rows),4,2,3),dtype=np.float32)
        at=0
        with zipfile.ZipFile(raw.ARCHIVE) as z:
            idx=raw.select(z,part)
            for j,((p,n),(w,x,y)) in enumerate(zip(idx,rows,strict=True)):
                r=raw.frame(z,n)
                require(w==p and np.array_equal(r[:,1],y),'Unaligned original')
                v=r[:,2:].reshape(len(x),4,2,3)
                require(np.allclose(np.linalg.norm(v,axis=-1),x,rtol=1.e-12,atol=1.e-12),'Axes')
                axes[at:at+len(x)]=v
                at+=len(x)
                if j%10==9:print(part,'triads',j+1,flush=True)
        require(at==len(axes),'Count')
        with saved.open('xb') as f:np.savez(f,axes=axes,key=np.array(key),fingerprint=np.array(digest(axes)))
    with np.load(saved,allow_pickle=False) as data:
        axes=data['axes']
        h=digest(axes)
        require(data['key']==key and h==str(data['fingerprint']),'Cache')
    sizes=np.cumsum([len(y) for _,_,y in rows])
    require(len(axes)==sizes[-1] and np.isfinite(axes).all(),'Missing')
    parts=np.split(axes,sizes[:-1])
    for (_,x,y),v in zip(rows,parts,strict=True):
        require(np.allclose(np.linalg.norm(v,axis=-1),x,atol=1.e-5,rtol=1.e-6),'Signal mismatch')
    return rows,parts,h

if __name__=='__main__':
    samples,v,h=signals('train')
    print('training only',len(samples),len(v),h)
