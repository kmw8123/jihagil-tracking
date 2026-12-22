"""Reproduce zero step causes from the historical online fallback, without marker labels."""
from collections import Counter
import json
import numpy as np
from slot_signal.orbit import centers,turn
from heading_rescue.gap import bridge
from . import control as c,radio


def reasons(arc,z,ok,start,ready,mask):
    i=np.arange(len(z))
    j=(i-12).clip(0)
    cum=np.cumsum(arc)
    step=cum-cum[j]
    seen=z-z[j]
    use=(i-12>=start)&ok&ok[j]&(abs(step)>2.)&(abs(seen)>2.)&(abs(seen)<18.)
    k=i[:,None]-np.arange(12)
    counts=(use[k.clip(0)]*(k>=start[:,None])*np.exp(-np.arange(12)/6.)).sum(1)
    return Counter(no_pair_support=int((mask&ready&(counts<1.5)).sum()),
        inconsistent_bearing=int((mask&ready&(counts>=1.5)).sum()),
        held_radio=int((mask&~ready).sum()))


def audit(job,r):
    with np.load(c.pm.cache(job,'full'),allow_pickle=False) as s:
        prior=s['prior']
        f=s['mag']
        d=s['delta']
    x=r['arc']
    z,ok,start=centers(prior,np.zeros_like(x),r['pts'],r['p'])
    v=turn(x,z,ok,start)
    t,ready,_=centers(prior,v,r['pts'],r['p'])
    _,select,chosen=bridge(t,ready,v,x,start)
    select&=r['absent']
    np.testing.assert_array_equal(select,r['take'])
    np.testing.assert_allclose(np.where(select,chosen,d),r['active'],rtol=0,atol=1.e-9)
    mask=(abs(d)>1.e-6)&(r['active']==0)
    counts=reasons(x,z,ok,start,ready,mask)
    if sum(counts.values())!=mask.sum():
        raise ValueError('Unattributed gaps')
    counts.update(ticks=len(x),magnetic=int(f.sum()),no_heading=int(r['absent'].sum()),
                  selected=int(select.sum()),interrupted=int(mask.sum()))
    return counts


def main():
    meta=c.load('radio')
    if meta['source']!=radio.signature():
        raise ValueError('Changed signal stream')
    counts=Counter()
    for job in c.pm.jobs():
        r=c.verified(radio.path(job),meta['files'])
        if r['absent'].any():
            counts.update(audit(job,r))
    expected=json.loads((c.HERE/'heading.json').read_text('utf8'))['counts']
    if counts['interrupted']!=expected['interrupted']:
        raise ValueError('Control drift')
    print(counts)
    obj=dict(source=c.hashfile(c.HERE/'dropout.py'),counts=counts)
    (c.HERE/'dropout.json').write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    main()
