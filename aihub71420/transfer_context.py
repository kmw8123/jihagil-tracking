"""Follow-up development experiment after the first replay. No changes to the app."""
from collections import Counter,deque
import json
from math import isfinite
import numpy as np
from threadpoolctl import threadpool_limits
from passage_match import selection as pm
from .transfer_data import observe
from .transfer_fusion import proposals
from .transfer_eval import score_walk,summary,REF,HERE
from .transfer_train import hashfile
from .importer import ROOT


class Confirmation:
    """Require two distinct, motion-consistent scans. A cached fix is never a second vote."""
    def __init__(self):
        self.count=0
        self.age=0
        self.fix=0j
        self.level=None
        self.gain=0.
        self.support=deque(maxlen=8)

    def step(self,baseline,velocity,take,obs,prob,points):
        floor=baseline[2]
        base=complex(*baseline[:2])
        if take or not np.isfinite(baseline).all() or not np.isfinite(velocity):
            self.__init__()
            return base,floor
        self.support.append(prob.copy())
        self.fix+=velocity
        self.age+=1
        if self.age>12:
            self.count=0
        f,x,y,q=obs
        if isfinite(f):
            pos=complex(x,y)
            if not isfinite(q) or q<.45 or not np.isfinite(pos):
                self.count=0
            else:
                agree=self.count>0 and f==self.level and abs(pos-self.fix)<=4.
                self.count=self.count+1 if agree else 1
                self.gain=min(q,self.gain) if agree else q
                self.fix=.65*pos+.35*self.fix if agree else pos
                self.level=f
                self.age=0
        if self.count<2 or self.age>9 or abs(base-self.fix)>15.:
            return base,floor
        # Independent decision from the existing navigation posterior, using already seen inputs.
        w=np.mean(self.support,axis=0)
        a=points[:,2]==self.level
        b=points[:,2]==floor
        same=w[a].sum()
        if self.level!=floor and (same<.50 or same<=w[b].sum()+.12):
            return base,floor
        eta=(.6 if self.count>=3 else .4)*self.gain*(1.-self.age/10.)
        delta=self.fix-base
        proposed=base+delta*min(eta,5./max(.01,abs(delta)))
        return proposed,self.level


def follow(d,screen,observations):
    state=Confirmation()
    prior=d['ref'].item()
    out=[]
    for args in zip(screen,d['active'],d['take'],observations,d['p'],strict=True):
        z,f=state.step(*args,d['pts'])
        if np.isfinite(prior) and np.isfinite(z):
            delta=z-prior
            if abs(delta)>1.5:
                z=prior+delta*1.5/abs(delta)
        prior=z
        out.append((z.real,z.imag,f))
    return np.array(out)


def run(job,mode):
    d=pm.load(pm.cache(job,mode))
    screen=pm.load(pm.final_file(job,mode))['screen']
    ev=observe(job,mode,d['start'][0])
    vote,_=proposals(job[0],ev,d['t'])
    views={'baseline':screen}
    count=Counter()
    for k in ('local','augmented'):
        v=follow(d,screen,vote[k])
        views[k]=v
        if mode=='none':
            np.testing.assert_allclose(v,screen,atol=1.e-7,rtol=0.,equal_nan=True)
        if (np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1)>1.50001).any():
            raise ValueError('Speed bound')
        count[k+'_xy']=int((np.linalg.norm(v[:,:2]-screen[:,:2],axis=1)>.01).sum())
        count[k+'_floor']=int((v[:,2]!=screen[:,2]).sum())
    for k,v in views.items():
        count[k+'_changes']=int((np.diff(v[:,2])!=0).sum())
    return score_walk(job,d,views),count


def main():
    meta={'source_sha256':hashfile(HERE/'transfer_context.py'),'modes':{}}
    for mode in pm.MODES:
        rows=[];counter=Counter()
        for job in pm.jobs():
            row,counts=run(job,mode)
            rows.append(row)
            counter.update(counts)
        report=summary(rows)
        if report['baseline']['pass5']!=REF[mode]['scores']['all']['selected']['pass5']:
            raise ValueError('Mismatch')
        meta['modes'][mode]={'scores':report,'counts':dict(counter)}
        print(mode,dict(counter),flush=True)
        for k,v in report.items():
            print(k,v['pass3'],v['pass5'],v['floor_count'],v['changes_joint'],v['vs_baseline']['5m'],flush=True)
    (ROOT/'walking-context.json').write_text(json.dumps(meta,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
