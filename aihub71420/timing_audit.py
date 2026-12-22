"""Aggregate retrospective diagnostics only. These counts never enter the estimator."""
from collections import Counter
import json
import numpy as np
from .timing import load,read,pm,ROOT
from .transfer_audit import coast


def audit(job,mode,signature):
    w=load(job,mode,signature)
    d=pm.load(pm.cache(job,mode))
    with np.load(pm.source(job),allow_pickle=False) as src:
        y=src['POSI']
    i,z=pm.clock(d,y)
    v=w['active']
    f=w['screen'][:,2]
    screen=w['screen'][:,0]+1j*w['screen'][:,1]
    a=w['goal']
    radio,rf,ok=coast(w['fix'],v)
    level=f[i]==y[1:,3]
    on=abs(screen[i]-z)<=5.
    g=abs(a[i]-z)<=5.
    r=ok[i]&(rf[i]==y[1:,3])&(abs(radio[i]-z)<=5.)
    xy=level&~on
    groups={'late':xy&g,'target_missed':xy&~g}
    c=Counter(joint=int((on&level).sum()),wrong_floor=int((~level).sum()),
              correct_despite_goal=int((level&on&~g).sum()),xy_only=int(xy.sum()),
              radio_correct_screen_wrong=int((xy&r).sum()),
              screen_correct_fresh_radio_wrong=int((on&level&ok[i]&~r).sum()))
    for name,mask in groups.items():
        c[name]=int(mask.sum())
        c[name+'_radio_correct']=int((mask&r).sum())
        c[name+'_over_15m']=int((mask&(abs(screen[i]-z)>15.)).sum())
        c[name+'_conflict']=int((mask&((w['level'][i]!=f[i])|w['take'][i])).sum())
        for seconds in (2,5,10):
            j=np.maximum(0,i-2*seconds)
            far=abs(screen[j]-z)>5.+1.5*(i-j)
            c[name+f'_too_far_{seconds}s']=int((mask&far).sum())
    return c


def main():
    manifest=read('timing')
    ref=read('station-transfer')['modes']
    out={}
    for mode in pm.MODES:
        totals=Counter()
        for job in pm.jobs():
            totals.update(audit(job,mode,manifest))
        if totals['joint']!=ref[mode]['scores']['stations_only']['pass5']:
            raise ValueError('Reconstruction mismatch')
        out[mode]=totals
        print(mode,dict(totals),flush=True)
    (ROOT/'timing-audit.json').write_text(json.dumps(out,indent=2),'utf8')


if __name__=='__main__':
    main()
