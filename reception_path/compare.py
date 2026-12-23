"""Evaluate the frozen coasting model on exactly the same three receiver policies."""
from collections import Counter
import numpy as np
from . import coast,fit,read,save,stamp,check,MODES,SITES
from .score import e,r,version as baseline


def version():
    return baseline()|fit.version()|stamp('compare.py mixture.json scores.json')


def predict(view,v,pulse,beta):
    # Explicit allowlist of channels. No radio history from before masking.
    x=coast.run(view,v,pulse,beta)
    n=len(view)//2
    np.testing.assert_allclose(x[:n],coast.run(view[:n],v[:n],pulse[:n],beta),rtol=0.,atol=1.e-8)
    return x


def main():
    src=version()
    index=r.ready()
    model=read('mixture')
    metrics=read('scores')
    check(model['source']==fit.version() and metrics['source']==baseline(),'Stale forecast')
    beta=np.array(model['beta'])
    out={}
    for mode in MODES:
        key=mode+'_'+mode
        predictions=[]
        motion=Counter()
        for s in SITES:
            for i in range(r.infer.rec.N[s]):
                d=r.load(s,i,index)
                raw=d[key]
                view=predict(raw,d[mode+'_v'],d[mode+'_pulse'].any(1),beta)
                motion.update(e.ev.motion(raw,view))
                motion.update(cuts=1,moved=int((np.linalg.norm(view[:,:2]-raw[:,:2],axis=1)>.1).sum()))
                predictions.append((s,i,d['t'],d['origin'],False,{'masked':raw,'coast':view}))
        rows=[e.row(*item) for item in predictions]
        val=e.group(rows)
        val['scores']['original']=val['scores'].pop('masked')
        val['paired']=val['paired']['coast']
        val['motion']=motion
        check(val['scores']['original']==metrics['scores'][key],'Baseline changed')
        out[mode]=val
        print(mode,val['scores']['coast'],val['paired']['5'],motion,flush=True)
    check(src==version() and index==r.ready(),'Changed files')
    save('effects',dict(source=src,groups=out))


if __name__=='__main__':
    main()
