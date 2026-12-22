"""Sequential validation for the lower-jitter branch, using all 56,533 full-mode samples."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing.live import W_KEYS,D_KEYS,recent_frames
from field_timing.zone_live import ZoneLive
from field_timing.audit import file
from .control import (HERE,OUT,pm,hashfile,get,manifest,read,verified,
                     load_control,path,setup,prediction,result,pos,motion,score_walk,summary)
from .difference import Difference,apply
from . import paired


class Stable:
    """Reuse the trained absolute-course matcher. Only smooth incremental corrections."""
    def __init__(self):
        self.field=ZoneLive()
        self.smooth=Difference('linear')

    def step(self,old,match):
        fast=self.field.step(old,match)[0]
        return self.smooth.step(old['route'],fast,old['take'] or old['level']!=fast[2])


def signature():
    return dict(paired.signature(),replay=hashfile(HERE/'replay.py'))


def main():
    sig=manifest()
    history=read('views')
    _,p=setup()
    controls=load_control()
    prev=result('paired')
    if prev['source']!=paired.signature():
        raise ValueError('Re-run paired')
    log=dict(source=signature(),ticks=0,changed=0,walks=0,worst=0.)
    rows=[]
    moves=Counter()
    for job in pm.jobs():
        sensor=prediction(job,p)
        old=verified(file(job,'full'),history)
        reference=verified(path(job,'full'),controls)
        expected=apply(reference,old['route'],'linear')
        tracker=Stable()
        q=np.asarray([tracker.step(recent_frames(old,W_KEYS,i),recent_frames(sensor,D_KEYS,i))
                      for i in range(len(expected))])
        np.testing.assert_allclose(q,expected,rtol=0.,atol=1.e-5)
        log['worst']=max(log['worst'],float(abs(pos(q)-pos(expected)).max()))
        log['changed']+=int((abs(pos(q)-pos(reference['screen']))>1.e-5).sum())
        log['ticks']+=len(q)
        log['walks']+=1
        moves.update(motion(reference,q))
        d=get(job,sig)
        rows.append(score_walk(job,d,dict(baseline=reference['screen'],linear=q)))
        if len(rows)%20==0:
            print('walks',len(rows),flush=True)
    scores=summary(rows)
    moves['ratio']=round(moves.pop('distance')/moves.pop('imu'),6)
    ref=prev['modes']['full']
    if (scores['linear']!=ref['scores']['linear'] or moves!=ref['motion']['linear'] or
        log['source']!=signature() or log['ticks']!=56533 or not log['changed']):
        raise ValueError('Mismatch in streaming mode')
    print(log['ticks'],log['changed'],log['worst'],flush=True)
    log.update(motion=moves,scores=scores['linear'])
    (OUT/'stream.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
