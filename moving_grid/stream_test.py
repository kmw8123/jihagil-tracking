"""Compare the one-row path to the whole recording, including differences due to FP rounding."""
from collections import Counter
import time
import numpy as np
from threadpoolctl import threadpool_limits
from . import live,generate as g,decision,evaluate as e,source,read,save,check,SITES


def main():
    sig=e.version('phone')|source('live.py stream_test.py results-phone.json')
    caches=e.cache.ready('phone')
    prepared=g.p.ready()
    files=g.ready('phone','validation')
    timings=[]
    differences=[]
    stats=Counter()
    grades=[]
    before=[]
    walks=0
    for name in SITES:
        net=g.learn.load(name,'phone')
        grid,_=g.survey(g.p.train(name,prepared),net,'phone')
        for i in range(g.c.infer.rec.N[name]):
            a=e.cache.load(name,i,'phone',caches)
            w=g.p.load((name,'validation',i),prepared)
            check(not {'mark','z','POSI'}&set(w),'Labels in validation')
            np.testing.assert_array_equal(w['t'],a['t'])
            s=live.PhoneTracker(grid,net)
            out=np.empty_like(a['base'])
            for j,t in enumerate(a['t']):
                start=time.perf_counter_ns()
                out[j]=s.tick(t,w['mag'][j],w['valid'][j],a['v'][j],a['base'][j])
                timings.append((time.perf_counter_ns()-start)/1.e6)
            prior=g.load('validation-phone',name,i,files)
            reference=decision.screen(prior,decision.deterministic(prior['x']))
            delta=np.linalg.norm(out[:,:2]-reference[:,:2],axis=1)
            differences.append(delta)
            stats.update(e.ev.motion(a['base'],out))
            y=e.ev.truth(name,i)
            grades.append(e.ev.evaluate(a['t'],out,y,a['origin']))
            before.append(e.ev.evaluate(a['t'],reference,y,a['origin']))
            walks+=1
        print(name,walks,len(timings),float(np.concatenate(differences).max()),flush=True)
    base=np.vstack(before)
    new=np.vstack(grades)
    ref=read('results-phone')['values']['support']['scores']
    check(e.ev.tables(base)==ref and walks==63 and len(timings)==56533 and
          sig==e.version('phone')|source('live.py stream_test.py results-phone.json')
          and prepared==g.p.ready() and files==g.ready('phone','validation') and
          caches==e.cache.ready('phone'),'Comparator changed')
    flips={str(k):int((e.ev.success(new,k)!=e.ev.success(base,k)).sum()) for k in (3,5)}
    diff=np.concatenate(differences)
    summary=dict(max_m=float(diff.max()),over_cm=int((diff>.01).sum()),over_m=int((diff>1.).sum()),
                 over_millimetre=int((diff>.001).sum()),flips=flips)
    clock={str(q):round(float(np.percentile(timings,q)),5) for q in (50,95,99,100)}
    print(summary,clock,e.ev.tables(new),flush=True)
    save('stream',dict(source=sig,walks=walks,stats=stats,scores=e.ev.tables(new),
                       differences=summary,ms=clock))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
