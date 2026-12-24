"""Descriptive post-score split by contemporaneous sensor availability, not a model input."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from timing_guard import audit
from radio_gate.evaluate import ev
from path_align import cache
from . import check,MODES,stamp,save,read


def version():
    return stamp('availability.py ../timing_guard/audit.json ../timing_guard/audit.py '
                 '../paired/score.py ../tracking/evaluate.py ../route_transfer/evaluate.py '
                 +' '.join('result-'+k+'.json' for k in MODES))


def trailing(bits,n):
    check(n>0 and bits.ndim==1 and bits.dtype==bool,'Invalid window')
    end=np.arange(len(bits))+1
    c=np.r_[0,bits.cumsum()]
    return c[end]>c[(end-n).clip(0)]


def flags(t0,data,t):
    grid=t[:,None]+np.arange(-24,1)*.02
    _,ok=audit.motion.at(data['AHRS'],grid,.16)
    pressure=audit.motion.median_pressure(data['PRES'],np.r_[t0,t])
    pos=audit.deduplicate(data['GNSS'],t,t0)
    fresh=np.zeros(len(t),bool)
    j=t.searchsorted(pos[:,0])
    fresh[j[j<len(t)]]=True
    return dict(heading=ok.any(1),pressure=np.isfinite(pressure[1:]),
                start_pressure=np.full(len(t),np.isfinite(pressure[0])),
                gps_10s=trailing(fresh,20))


def main():
    src=version()
    screens={}
    masks={}
    for mode in MODES:
        complete={}
        for s,i,w in cache.walks(mode):
            if (s,i) not in masks:
                t0,data=audit.read_walk(s,i)
                masks[s,i]=(w['t'],flags(t0,data,w['t']))
            else:
                np.testing.assert_array_equal(w['t'],masks[s,i][0])
            complete[s,i]=w['base'],w['origin']
        screens[mode]=complete
    check(len(masks)==63 and all(set(d)==set(masks) for d in screens.values()),'Missing streams')
    base=read('../timing_guard/audit')
    counts=Counter()
    parts={k:{} for k in MODES}
    for (s,i),(t,available) in masks.items():
        y=ev.truth(s,i)
        at=t.searchsorted(y[1:,0],side='right')-1
        counts.update(walks=1,marks=len(at),ticks=len(t),no_heading=int((~available['heading']).sum()),
              no_pressure=int((~available['pressure']).sum()),no_start=int(not available['start_pressure'][0]))
        for mode in MODES:
            path,origin=screens[mode][s,i]
            norm=ev.evaluate(t,path,y,origin)
            for key,on in available.items():
                for yes,label in ((True,'present'),(False,'absent')):
                    part=norm[on[at]==yes]
                    c=parts[mode].setdefault(key+'_'+label,Counter())
                    if not len(part):
                        continue
                    correct=part[:,1]==1
                    c.update(walks=1,marks=len(part),floor_error=int((~correct).sum()),
                         horizontal_error=int((correct&(part[:,0]>5)).sum()),
                         pass3=int((correct&(part[:,0]<=3.)).sum()),
                         pass5=int((correct&(part[:,0]<=5.)).sum()),
                         changed=int(part[:,2].sum()))
    check(counts['no_start']==12 and counts['no_pressure']==15101 and counts['ticks']==56533
          and counts['marks']==691 and base['source']==audit.stamp(),'Timing parity')
    for mode,d in parts.items():
        ref=read('result-'+mode)['groups']['all']['scores']['previous']
        for key in ('heading','pressure','start_pressure','gps_10s'):
            c=d[key+'_present']+d[key+'_absent']
            check(c['marks']==691 and c['changed']==98 and c['floor_error']==691-ref['floor_count']
                 and c['horizontal_error']==ref['wrong_xy_only'] and c['pass5']==ref['pass5']
                 and c['pass3']==ref['pass3'],'Partition')
    check(src==version(),'Input changed')
    save('availability',dict(source=src,counts=counts,parts=parts))
    print(dict(counts),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
