"""Estimate displacement uncertainty using training buildings only.

No floor plan, radio keys, origin database or future labels are retained.
"""
import json
from pathlib import Path
import numpy as np
from tracking.train import xy
from unseen_site import source as sc, fit, model

HERE=Path(__file__).resolve().parent

def calibration():
    lock=json.loads((sc.HERE/'fit.json').read_text('utf8'))
    net={k:np.array(q['data'],dtype=q['dtype']) for k,q in json.loads(
        (sc.HERE/'weights.json').read_text('utf8')).items()}
    sc.check(lock['inputs']==fit.code() and fit.digest(net)==lock['model_hash'],'Changed model')
    sc.check(lock['train']==sc.TRAIN and lock['val']==sc.VAL,'Wrong split')
    errors={s:[] for s in sc.TRAIN}
    counts={s:0 for s in sc.TRAIN}
    for s,f in sc.files(sc.TRAIN):
        w=sc.view(s,f)
        pred=model.predict(w,net,lock['alpha'])
        y=sc.label(f)
        z=xy(y,y[0,1:3])
        counts[s]+=1
        j=np.searchsorted(w['t'],y[:,0],side='right')-1
        for k in range(1,len(y)):
            dt=y[k,0]-y[k-1,0]
            if not 2<=dt<=20 or y[k,3]!=y[k-1,3] or j[k-1]<0:continue
            c=pred[j[k-1]:j[k]+1,:2]
            if not np.isfinite(c).all():continue
            true=complex(*(z[k]-z[k-1]))
            movement=complex(*(c[-1]-c[0]))
            if not abs(true)>=2 or abs(movement)<.1:continue
            ratio=movement/true
            errors[s].append([float(np.log(abs(ratio))),float(np.angle(ratio))])
    sc.check(counts==sc.TRAIN,'Building count changed')
    info={}
    for s,e in errors.items():
        a=np.abs(e)
        sc.check(len(a)>10,'Too few training displacements')
        q=np.median(a,axis=0)/.67448975
        info[s]=dict(segments=len(a),speed_log=float(q[0]),angle_rad=float(q[1]))
    # Robust across buildings; do not let the largest site dominate.
    avg={k:float(np.median([a[k] for a in info.values()])) for k in ['speed_log','angle_rad']}
    return dict(buildings=info,prior=avg,train=counts,model=lock['model_hash'],
                validation=lock['val'],test_used=False,seconds=[2,20],min_chord_m=2)
if __name__=='__main__':
    out=calibration()
    sc.save_json(HERE/'calibration.json',out)
    print(out)
