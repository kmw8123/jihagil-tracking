"""Post hoc delay audit. This uses future estimates for scoring, never correction."""
from collections import Counter,defaultdict
import numpy as np
from .audit import HERE,YEARS,VAL,path,source,load,checksum,verify


def collect():
    result=defaultdict(Counter)
    for yr in YEARS:
        for i in range(VAL[yr]):
            job=yr,'validation',i
            d=load(path(job))
            with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
            levels=d['prior'][:,2]
            t=d['t']
            for j in range(1,len(y)):
                before,now=y[j-1:j+1,3]
                q=y[j,0]
                r=t.searchsorted(q,side='right')-1
                if levels[r]==now:continue
                typ='pressure' if d['pressure'] else 'absent'
                tag='change' if before!=now else 'same'
                end=y[j+1,0] if j+1<len(y) else np.inf
                hits=t[(t>q)&(t<end)&(levels==now)]
                c=Counter(wrong=1,still_previous=int(before!=now and levels[r]==before))
                for dt in (2,5,10):
                    enough=q+dt<=min(t[-1],end)
                    c['observed_'+str(dt)]=int(enough)
                    c['hit_'+str(dt)]=int(enough and bool(len(hits)) and hits[0]<=q+dt)
                if j==len(y)-1:c['last_marker']=1
                for k in ('all',tag,typ+'_'+tag):result[k].update(c)
    return result


if __name__=='__main__':
    data=collect()
    print(data)
    verify(HERE/'windows.json',dict(summary=data,hashes={k:checksum(HERE/k)
          for k in ('audit.json','windows.py')}))
