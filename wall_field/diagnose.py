"""Retrospective error attribution only. Never used by the predictor."""
from collections import Counter
import json
import numpy as np
from . import atlas,control as c,train


def window(ok,i,width):
    past=ok[max(0,i-width):i].any()
    future=ok[i+1:i+1+width].any()
    return ('both' if past and future else 'earlier' if past else 'later' if future else 'neither')


def trajectory(s,q,i,layer):
    z=s[:,0]+1j*s[:,1]
    a=abs(z-q)
    near=(a<=5.)&(s[:,2]==s[i,2])
    count=Counter(total=1)
    for seconds in (2,5,10):
        count[f'{seconds}s_'+window(near,i,seconds*2)]+=1
    if layer is None:
        count['no_drawing']+=1
    else:
        x=np.array([z[i],q])
        raw,support,comp,ok=layer.at(x)
        inside=ok&(abs(raw-x)<=.7)
        count.update(covered=1,estimated_far=int(ok[0] and not inside[0]),
            reference_far=int(ok[1] and not inside[1]),estimate_outside_image=int(not ok[0]),
            reference_outside_image=int(not ok[1]),both_near=int(inside.all()),
            far_from_survey=int(ok[0] and abs(x[0]-support[0])>.7),
            same_component=int(comp[0]!=0 and comp[0]==comp[1]),
            distinct_components=int((comp>0).all() and comp[0]!=comp[1]))
    return count


def main():
    ctrl,fields=train.check()
    report=dict(source=c.hashfile(c.HERE/'diagnose.py'),modes={k:{} for k in c.MODES})
    year=None
    for job in c.pm.jobs():
        if year!=job[0]:
            year=job[0]
            layers=atlas.load(year,4,fields)
        w=c.inputs(job,ctrl['files'])
        with np.load(c.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        idx,q=c.pm.clock(w,y)
        for m,stats in report['modes'].items():
            s=w[m]
            n=0
            for i,a,f in zip(idx,q,y[1:,3],strict=True):
                if s[i,2]!=f or abs(complex(*s[i,:2])-a)<=5.:
                    continue
                ci=trajectory(s,a,i,layers.get(f))
                stats.setdefault(year,Counter()).update(ci)
                stats.setdefault('all',Counter()).update(ci)
                n+=1
            if n:
                for label in (year,'all'):
                    stats[label]['walks']+=1
    prior=json.loads((c.HERE/'metrics.json').read_text('utf8'))
    for m,stats in report['modes'].items():
        count=stats['all']['total']
        if count!=prior['modes'][m]['scores']['baseline']['wrong_xy_only']:
            raise ValueError('Different errors')
        for t in (2,5,10):
            if sum(v for k,v in stats['all'].items() if k.startswith(f'{t}s_'))!=count:
                raise ValueError('Clock issue')
    print(report['modes']['fast']['all'])
    (c.HERE/'diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    main()
