"""Score all options, never exposing a reference clock or marker to the selector."""
import numpy as np
from history_rank import estimator as est
from future_risk import trees
from . import features as ft

NAMES=('plain','masked','arc','only')


def choose(data,bank):
    p=data['points']
    row,col=np.nonzero(data['valid'])
    x=ft.features(data,row,col)
    original=col<ft.BASE
    weights={key:np.full(p.shape,-np.inf) for key in ('plain','arc')}
    weights['arc'][row,col]=trees.predict(bank['arc'],x)
    weights['plain'][row[original],col[original]]=trees.predict(bank['plain'],x[original])
    weights['masked']=weights['arc'].copy()
    weights['masked'][:,ft.BASE:]=-np.inf
    weights['only']=weights['arc'].copy()
    weights['only'][:,:ft.BASE]=-np.inf
    result={}
    for key in NAMES:
        score=weights[key]
        k=score.argmax(1)
        idx=np.arange(len(k)),k
        result[key]=p[idx],score[idx],k
    return result


def predict(atlas,a,view,old,radio,models,n):
    q={k:v[:(n+1)//2] if k in ('score','z') else v[:n] for k,v in a.items()
       if k in ('s','v','z','score')}
    data=ft.gather(atlas,q,view[:n],old[:n],radio,np.arange(n))
    result={}
    for key,(point,gain,col) in choose(data,models).items():
        screen,active=est.adjust(q['s'],old[:n],q['v'],point,gain,.10)
        result[key]=dict(screen=screen,point=point,gain=gain,col=col,active=active)
    keep={k:data[k] for k in ('points','valid','near','near_ok','depth')}
    return result,keep
