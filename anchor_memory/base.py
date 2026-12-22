"""Use the last verified strict screen. No access to test recordings."""
from pathlib import Path
import json
import numpy as np
from sequence_match import collect as c,diagnose as ds,policy,features
from sequence_match.collect import p
from signal_sequence.early import before
from signal_sequence import evaluate as evaluation
from tracking.train import xy as meters
from wall_field.diagnose import window

HERE=Path(__file__).resolve().parent
OUT=p.ROOT/'anchor-memory'
MODES=p.c.MODES
xy=features.xy


def version(*keys):
    return {k:p.hashfile(HERE/(k+'.py')) for k in ('base',*keys)}|dict(
        alignment=ds.evaluate.version(),diagnose=p.hashfile(Path(ds.__file__)),
        previous=p.hashfile(c.HERE/'metrics.json'))


def dump(name,obj):
    (HERE/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


class Archive:
    def __init__(self):
        self.ctrl=p.c.load('control')['files']
        self.retrieval=c.ready()
        self.weights=ds.output()
        if self.ctrl is None:
            raise ValueError('Missing display')

    def screen(self,job,w,m):
        v=w['v'][MODES.index(m)]
        r=c.load(job,m,self.retrieval)
        score=ds.load(job,m,self.weights)
        _,screens,_=policy.choose(w[m],v,r,score)
        return screens['strict'],v,r

    def raw(self,job):
        return p.c.inputs(job,self.ctrl)


def tags(old,s,v,z,i,truth):
    floor=s[i,2]==truth
    new=(abs(xy(s)[i]-z)<=5.)&floor
    out=[]
    for j,t in enumerate(i):
        if new[j]:
            out.append('hit')
        elif not floor[j]:
            out.append('floor')
        elif old[t,2]==truth[j] and abs(xy(old)[t]-z[j])<=5.:
            out.append('lost')
        else:
            out.append(window((old[:,2]==truth[j])&(abs(xy(old)-z[j])<=5.),t,10))
    return np.array(out)
