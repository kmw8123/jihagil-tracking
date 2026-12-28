"""Pre-scoring adapter for a clock reversal. No label or fitted parameters used."""
import json,hashlib
from io import BytesIO
import numpy as np
import pandas as pd
from . import fetch as f
from .fit import verify_lock,sha
from .. import manifest as m

def reject_late(t,x,p):
    m.check(np.isfinite(t).all() and t[0]==0,'Invalid time reference')
    ordered=np.maximum.accumulate(t)
    keep=t>=ordered
    # Mark the next received row, without revising the pre-gap measurements.
    # A trailing reversal has no valid subsequent scoring timestamp.
    bad=np.flatnonzero(keep[1:]&~keep[:-1])+1
    x=x.copy();p=p.copy()
    x[bad]=np.nan;p[bad]=np.nan
    return t[keep],x[keep],p[keep],int(np.sum(~keep))

def main():
    verify_lock()
    failures=json.loads((f.CACHE/'validation-failed.json').read_text('utf8'))
    m.check(len(failures)==1 and failures[0][1]=='ValueError','Review failure ledger')
    r,=[row for row in f.inventory() if row.file_id==failures[0][0]]
    f.allow(r,'validation')
    dest=f.CACHE/(str(r.file_id)+'.npz')
    temp=f.CACHE/'validation-failed.bin'
    raw=temp.read_bytes() if temp.exists() else f.read_prefix(r,'validation')
    m.check(len(raw)==min(f.LIMIT,r.original_bytes),'Length')
    b=raw[:raw.rindex(b'\n')+1]
    m.check(b.splitlines()[0].decode('utf-8-sig').strip().split(',')==r.columns,'Header')
    names=['time',*f.COLUMNS,'P(Pa)']
    frame=pd.read_csv(BytesIO(b),encoding='utf-8-sig',usecols=names)
    times=pd.to_datetime(frame['time'],utc=True,format='ISO8601')
    t=(times-times.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    a=frame[f.COLUMNS].to_numpy(dtype='float64').reshape(-1,3,3)
    x=np.linalg.norm(a,axis=2)
    p=frame['P(Pa)'].to_numpy(dtype='float64')
    m.check(int((np.diff(t)<0).sum())==1 and round(float(np.diff(t).min()),3)==-.121,'Different input issue')
    t,x,p,dropped=reject_late(t,x,p)
    expected=dict(t=t,x=x,p=p,digest=hashlib.sha256(raw).hexdigest(),split='validation',group=f.KEY)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as old:
            for k,v in expected.items():np.testing.assert_equal(old[k],np.asarray(v))
    else:
        with dest.open('xb') as fp:np.savez_compressed(fp,**expected)
    if temp.exists() and sha(temp.read_bytes())==expected['digest'] and not temp.is_symlink():
        temp.unlink()
    print('Clock reversals 1, rejected rows',dropped,'invalid first new rows',np.isnan(p).sum())

if __name__=='__main__':main()
