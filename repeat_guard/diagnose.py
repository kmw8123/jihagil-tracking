"""Post-hoc proposal removal. Never used as a source of live decisions."""
from collections import Counter
import numpy as np
from graph_walker.dev import previous
from horizon_policy import policy as hp
from corridor_return.ablate import launches
from map_filter.evaluate import require
from .live import Quiet

CUTS=('single','four','quiet')


def clear_index(frames,risk,i):
    quiet=Quiet()
    quiet.start()
    for k in range(i+1,len(frames)):
        if quiet.observe(frames[k].valid,risk[k]):
            return k
    return len(frames)


def compare(paths,frames,shadow,chosen,yaw,v,risk,t,base,actual,truth):
    shown,flags,stats=actual
    orig=launches(flags)
    require(len(orig)==stats['starts'],'Count')
    times=truth.time[truth.use]
    j=previous(t,times)
    valid=(j>=0)&(times-t[j]<.25+1.e-9)
    def correct(x):
        return valid & (np.linalg.norm(x[j]-truth.points[truth.use],axis=1)<=5.)
    before=correct(base[0])
    now=correct(shown)
    lost=before & ~now
    saved=~before & now
    summary=Counter(starts=len(orig),loss=int(lost.sum()),gain=int(saved.sum()))
    recovered={k:np.zeros(len(j),bool) for k in CUTS}
    erased={k:np.zeros(len(j),bool) for k in CUTS}
    for i in orig:
        clear=clear_index(frames,risk,i)
        for k,end in zip(CUTS,(i+1,i+hp.H,clear),strict=True):
            blocked=chosen.copy()
            end=min(end,len(chosen))
            blocked[i:end]=[(None,0.)]*(end-i)
            result,applied,_=hp.replay(paths,frames,shadow,blocked,yaw,v,'positive')
            np.testing.assert_array_equal(result[:i],shown[:i])
            require(not applied[i:end].any(),'Still active inside suppression')
            if k=='single':
                summary.update(nextTick=int(applied[i+1:i+2].any()),
                         withinFour=int(applied[i+1:i+hp.H].any()),
                         beforeClear=int(applied[i+1:clear].any()))
            other=correct(result)
            recovered[k]|=lost & other
            erased[k]|=saved & ~other
    for k in CUTS:
        summary.update({k+'Restored':int(recovered[k].sum()),k+'Erased':int(erased[k].sum()),
                        k+'Extra':int((recovered[k]&~recovered['single']).sum())})
    summary['unexplained']=int((lost&~np.logical_or.reduce(list(recovered.values()))).sum())
    return summary
