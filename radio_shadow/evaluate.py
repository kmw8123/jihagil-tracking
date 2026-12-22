"""Score all measured locations and replay truncated traces to audit decisions."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from field_turn.audit import aggregate,details
from turn_arrival.evaluate import measure
from . import policy,streams as st,predict,audit

b=st.b


def version():
    return predict.source()|st.code('evaluate.py','audit.py','audit.json','../aihub71420/transfer_eval.py',
            '../field_turn/audit.py','../turn_arrival/evaluate.py','../aihub71420/brake_eval.py')


def total(rows,info,stats,changes,requested,cuts,peak):
    reference=st.jsonfile(st.HERE.parent/'cross_support/metrics.json')['modes']['full']
    scores=b.p.c.ctl.summary(rows)
    if any(scores['baseline'][k]!=v for k,v in reference['scores']['guard'].items() if k!='vs_baseline'):
        raise ValueError('Unpaired control')
    strata=aggregate(rows,info)
    for name,entry in scores.items():
        x=stats[name]
        x['ratio']=round(x.pop('distance')/x.pop('imu'),6)
        if (entry['references']!=691 or entry['floor_count']!=684 or entry['missing'] or
                entry['changes']!=98 or changes[name]['changed_ticks'] or x['ticks']!=56533):
            raise ValueError('Incomplete assessment or floor changes')
        delta=entry['vs_baseline']['5m']
        print(name,entry['pass3'],entry['pass5'],delta['gain'],delta['loss'],entry['changes_joint'],
              x['reverse'],x['reverse_2s'],requested[name],flush=True)
    if stats['baseline']['reverse']!=reference['motion']['guard']['reverse'] or cuts!=691 or peak>1.50001:
        raise ValueError('Invalid display')
    return dict(scores=scores,subsets=strata,motion=stats,changes=changes,
                requests=requested,cuts=cuts,peak_step=round(peak,8))


def run(load,choose):
    rows,info=[],[]
    stats,changes,requested={},{},Counter()
    cuts,peak=0,0.
    files=st.ready()
    for job in b.p.pm.jobs():
        w=st.get(job,files)
        d=load(job)
        s=w['full']
        v=w['full_v']
        views,masks=choose(s,v,d)
        base=dict(screen=s,active=v)
        measure(base,views,stats,changes)
        for k,x in views.items():
            if not np.isfinite(x).all() or not np.array_equal(x[0],s[0]):
                raise ValueError('Incomplete screen or moved start')
            peak=max(peak,float(abs(np.diff(b.xy(x))).max()))
        requested.update({k:int(mask.sum()) for k,mask in masks.items()})
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        t=w['t']
        for tick in t.searchsorted(y[1:,0],side='right'):
            if not 0<tick<=len(v):
                raise ValueError('Outside replay')
            trimmed={k:val[:tick] for k,val in d.items()}
            short,requests=choose(s[:tick],v[:tick],trimmed)
            predict.check(views,short,tick)
            predict.check(masks,requests,tick)
            cuts+=1
        info.append({**details(job,w,base,y),**{k:x.tolist() for k,x in audit.masks(job[0],y).items()}})
        rows.append(b.p.c.ctl.score_walk(job,w,views))
    if st.ready()!=files:
        raise ValueError('Inputs changed')
    out=total(rows,info,stats,changes,requested,cuts,peak)
    for k in out['scores']:
        group=out['subsets'][k]['subsets']
        hit=np.concatenate([v[k][:,1] for _,v in rows])
        for tag in ('repeated','new_pair','known_ends','new_end'):
            mask=np.concatenate([r[tag] for r in info])
            group[tag]=dict(count=int(mask.sum()),pass5=int(hit[mask].sum()))
    out['walks']=len(rows)
    return out


def main():
    src=version()
    files=predict.frozen()
    data=run(lambda job:predict.get(job,files),policy.choose)
    if src!=version() or files!=predict.frozen():
        raise ValueError('Changed model or inputs')
    st.dump(st.HERE/'metrics.json',dict(source=src,**data))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
