"""Descriptive drift audit on the fixed, unassisted validation baseline only."""
from collections import defaultdict
import numpy as np
from .run import HERE,record,files,load_geo,evaluate,dump,stats

def run():
    g=load_geo('2022')
    pooled=defaultdict(list)
    for i in range(24):
        j='2022','validation',i
        raw,o,d,s,a,base=record(j)
        y=np.load(files(j)[1],allow_pickle=False)
        e=evaluate(d['t'],base,y,g['origin'])
        pressure='pressure' if np.isfinite(o['p'][0]) else 'no_pressure'
        pooled[pressure].append(e)
        pooled[pressure+('_attitude' if len(a) else '_no_attitude')].append(e)
        k=np.searchsorted(d['t'],y[1:,0],side='right')-1
        late=(y[1:,0]-s[0])>60
        for tag,mask in [('low',abs(d['az'][k])<.15),('other',abs(d['az'][k])>=.15)]:
            if (late&mask).any():pooled['later_'+tag].append(e[late&mask])
    agg={}
    for key,parts in pooled.items():
        e=np.vstack(parts)
        row=stats(e)
        row['records_contributing']=len(parts)
        row['over_50m']=int((e[:,0]>50).sum())
        row['over_100m']=int((e[:,0]>100).sum())
        agg[key]=row
        print(key,row['records_contributing'],len(e),row['pass5'],row['over_50m'],row['over_100m'])
    return agg

if __name__=='__main__':dump(HERE/'tail.json',run())
