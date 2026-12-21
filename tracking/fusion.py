"""Stage two. Floor fallback comparison and optional RF correction, never a mandatory input."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .evaluate import evaluate,metrics,validation,filter_path
from .source import YEAR,SITE,TARGET,dump
from .validate import options
import json

def base():
    row=json.loads((TARGET/'validation.json').read_text())
    return options()[row['selected']]

def combine(path,rf,valid,use_pressure,threshold):
    # Propagate relative movement, update only when repeated radio clusters agree.
    out=path.copy()
    shift=np.zeros(2)
    current=None; duration=0;votes=0; mismatch=0
    for i,(x,y,f,q) in enumerate(rf):
        shift*=.997
        if q>=threshold:
            if current is not None and np.linalg.norm([current[0]-x,current[1]-y])<6 and f==current[2]:
                duration+=1
            else:duration=1
            current=(x,y,f)
            if duration>=3:
                gain=min(.65,.14+q*.65)
                shift+=(np.array([x,y])-path[i,:2]-shift)*gain
                if duration>=5 and not use_pressure:
                    votes=f
                    mismatch=14
        else:duration=0
        if mismatch:
            out[i,2]=votes
            mismatch-=1
        out[i,:2]+=shift
    return out

def evaluate_record(name,raw,y,obs,radio,candidate,try_linear):
    with np.load(TARGET/"speed.npz") as f:model=dict(f)
    with np.load(SITE/"map.npz") as f:geo=dict(f)
    has_pressure=np.isfinite(obs["p"][0])
    variants={}
    ref=filter_path(raw,obs,y[0],geo,model,**candidate)[0]
    variants['chosen']=ref
    if try_linear:
        variants['linear']=ref if has_pressure else filter_path(raw,obs,y[0],geo,model,**candidate,linear=True)[0]
    signals=radio[:,:3].copy()
    signals[radio[:,3]<1.e-6]=np.nan
    variants['radio']=signals
    for key,arr in list(variants.items()):
        if key=='radio':continue
        for threshold in [.08,.24]:
            variants[f'{key}_rf{threshold}']=combine(arr,radio,obs["valid"],has_pressure,threshold)
    return {k:evaluate(obs["t"],path,y,geo["origin"]) for k,path in variants.items()}

def val_one(i):
    name,raw,y,obs=next(validation({i}))
    rf=np.load(SITE/'rf'/(name+'.npz'))['pred']
    return name,evaluate_record(name,raw,y,obs,rf,base(),YEAR=='2022')

def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=dict(pool.map(val_one,range(24 if YEAR=='2022' else 2)))
    totals={k:metrics(np.vstack([v[k] for v in results.values()])) for k in next(iter(results.values()))}
    selected=max([k for k in totals if '_rf' not in k and k!='radio'],key=lambda k:totals[k]['joint'])
    aux=max([k for k in totals if k.startswith(selected+'_rf')],key=lambda k:totals[k]['joint'])
    dump(TARGET/'fusion_validation.json',dict(summary=totals,primary=selected,auxiliary=aux,config=base()))
    print(YEAR,selected,aux,{k:v['joint'] for k,v in totals.items()})

if __name__=='__main__':main()
