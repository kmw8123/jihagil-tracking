"""Post-hoc overlap only. No joint controller has access to the true winning mode."""
from collections import Counter
import json
import numpy as np
from .control import (HERE,OUT,pm,hashfile,get,manifest,verified,load_control,
                     path,result,pos,ARMS)


def main():
    sig=manifest()
    controls=load_control()
    summary=Counter()
    sites={}
    for job in pm.jobs():
        d=get(job,sig)
        views={k:verified(path(job,k),controls)['screen'] for k in ARMS}
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,q=pm.clock(d,y)
        floor={k:s[i,2]==y[1:,3] for k,s in views.items()}
        near={k:abs(pos(s)[i]-q)<=5. for k,s in views.items()}
        good={k:near[k]&floor[k] for k in ARMS}
        fixed=floor['fast']
        miss=fixed&~near['fast']
        raw=np.logical_or.reduce(list(good.values()))
        xy=np.logical_or.reduce(list(near.values()))
        gap=good['none']|good['sparse']
        c=Counter(n=len(q),any_mode=int(raw.sum()),any_xy=int(xy.sum()),
                  recover_full=int((miss&good['full']).sum()),
                  recover_none=int((miss&good['none']).sum()),
                  recover_sparse=int((miss&good['sparse']).sum()),
                  recover_either_mask=int((miss&gap).sum()),
                  recover_all=int((miss&raw).sum()),missed_on_all=int((miss&~raw).sum()),
                  visible_when_separated=int((miss&(abs(pos(views['fast'])[i]-pos(views['none'])[i])>5.)).sum()),
                  same_floor_limit=int((fixed&raw).sum()),
                  floor_can_change=int((~fixed&raw).sum()))
        for k in ARMS:
            c[k]=int(good[k].sum())
        sites.setdefault(job[0],Counter()).update(c)
        summary.update(c)
    ref=result('audit')['modes']
    if any(summary[k]!=ref[k]['score']['pass5'] for k in ARMS):
        raise ValueError('Modes not aligned')
    if (summary['fast']+summary['recover_all']!=summary['same_floor_limit'] or
        summary['floor_can_change']+summary['same_floor_limit']!=summary['any_mode']):
        raise ValueError('Overlapping upper bound')
    data=dict(source=hashfile(HERE/'overlap.py'),sites=sites,total=summary)
    print('upper bounds only',summary)
    print('sites',[(k,r['n'],r['fast'],r['any_mode'],r['missed_on_all']) for k,r in sites.items()])
    (OUT/'overlap.json').write_text(json.dumps(data,indent=2),'utf8')


if __name__=='__main__':
    main()
