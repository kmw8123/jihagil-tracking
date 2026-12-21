import json
import numpy as np
from tracking.evaluate import validation,scoring,filter_path,evaluate,metrics
from tracking.source import ROOT,SITE,TARGET,YEAR,dump,parse
from tracking.motion import encode
from tracking.filter import floor_track
from .guard import guarded as vertical_track

def records(part):
    if part=='validation':yield from validation()
    elif YEAR=='2020':
        from discovery.ipin2020 import archive,split_members,scoring_refs
        with archive() as z:
            n=split_members(z.namelist())['test'][0]
            r=parse(z.read(n)); r.pop('POSI')
            y=scoring_refs(z,n)
            yield 'replay',r,y,encode(r,y[0,0])
    else:yield from scoring()

def main():
    if not (TARGET/'test.json').exists():raise ValueError("Must close holdout first")
    if YEAR=='2020':
        from library.eval import get_geo
        geo=get_geo(False,True)
        full=get_geo(True,True)
    else:geo=dict(np.load(SITE/'map.npz'))
    model=dict(np.load(TARGET/'speed.npz'))
    report={}
    for part in ['validation','replay']:
        a=[];b=[];m=[];alt=[];skipped=0
        for n,r,y,o in records(part):
            if not np.isfinite(o['p'][0]):
                skipped+=len(y)-1;continue
            s=y[0]
            original=floor_track(o,geo,s[3])
            change=vertical_track(o,geo,s[3])
            ix=np.searchsorted(o['t'],y[1:,0],side='right')-1
            a.extend(original[ix,1]==y[1:,3])
            b.extend(change[ix,1]==y[1:,3])
            if part=='replay' and YEAR=='2020':
                for g,store in [(geo,m),(full,alt)]:
                    path=filter_path(r,o,s,g,model,enhanced=True,attitude=True,sigma=3.,vertical=change)[0]
                    store.append(evaluate(o['t'],path,y,g['origin']))
        rep=dict(references=len(a),no_barometer=skipped,initial=int(sum(a)),adaptive=int(sum(b)))
        if m:
            rep['joint']=metrics(np.vstack(m))
            rep['plan_joint']=metrics(np.vstack(alt))
        report[part]=rep
        print(YEAR,part,rep,flush=True)
    dump(ROOT/'recovery'/(YEAR+'_guard.json'),report)
if __name__=='__main__':main()
