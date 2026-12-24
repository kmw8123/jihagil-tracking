"""Join sealed display tracks with measured post-start observations for scoring only."""
from collections import Counter,defaultdict
import numpy as np
from floor_atlas.conditional import interval
from signal_match.score import seq,undirected
from route_transfer import evaluate as ev
from yaw_anchor import evaluate as metrics,motion
from . import inputs,infer,field,check,stamp,save,read,ALL

ARMS=('previous',*infer.ARMS)


def version():
    return infer.version()|stamp('frozen.json audit.json evaluate.py ../route_transfer/evaluate.py '
         '../yaw_anchor/evaluate.py ../signal_match/score.py ../tracking/evaluate.py')


def display(b,r):
    a=ev.motion(b,r)
    z=field.coords(r)
    step=np.diff(z)
    i=np.flatnonzero(abs(step)>.1)
    flips=motion.reverse(step[i[:-1]],step[i[1:]])
    return Counter(ticks=len(r),gaps=int((~np.isfinite(z)).sum()),
         changed=int((abs(z-field.coords(b))>.1).sum()),
         direct=int(motion.reverse(step[:-1],step[1:]).sum()),
         within_two=int((flips&(np.diff(i)<=3)).sum()),long=a['reverse_2s'])


def groups(s,y):
    return ('all','multi' if np.any(np.diff(y[:,3])) else 'single',
            ('reversed' if s=='CAR' else 'other') if s in ev.site17.SITES else s)


def compare(rows):
    scores=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    diffs=defaultdict(dict)
    for s,i,d,paths in rows:
        t,b,origin=[d[k] for k in ('t','base','origin')]
        y=ev.truth(s,i)
        key=(s,undirected(seq(y)))
        for name,r in paths.items():
            counts[name].update(display(b,r))
            e=ev.evaluate(t,r,y,origin)
            n=int(((e[:,0]<=5.)&(e[:,1]==1)).sum())
            if name=='previous':
                original=n
            diffs[name].setdefault(key,np.zeros(2,int))[:]+=[len(e),n-original]
            for g in groups(s,y):
                scores[g][name].append(e)
    grades={g:{k:dict(metrics.scores(a),**metrics.paired(x['previous'],a)) for k,a in x.items()}
            for g,x in scores.items()}
    return dict(groups=grades,display=counts,paired={k:interval(v) for k,v in diffs.items()})


def report(key,r):
    print(key,[(k,v['pass3'],v['pass5'],v['gained'],v['lost'],v['p90'],r['display'][k]['direct'])
          for k,v in r['groups']['all'].items()],flush=True)
    for group in (('other','reversed') if key=='external' else ('multi',)):
        print(group,[v['pass5'] for v in r['groups'][group].values()],flush=True)


def main():
    src=version()
    idx=inputs.ready()
    predictions=infer.ready()
    data={}
    for mode in ALL:
        result=compare((s,i,d,dict(previous=d['base'],**infer.load(mode,s,i,predictions)))
                    for s,i,d in inputs.rows(mode,idx))
        ref=read('audit')['groups'][mode]['all']['summary']
        check(all(result['groups']['all']['previous'][k]==v for k,v in ref.items()),'Control')
        report(mode,result)
        data[mode]=result
    check(src==version(),'Source changed')
    save('scores',dict(source=src,scores=data))


if __name__=='__main__':
    main()
