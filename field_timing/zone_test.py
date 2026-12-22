"""Replay every masked update through the bounded-memory display interface."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .live import W_KEYS,D_KEYS,recent_frames
from .zone_live import ZoneLive
from .train import read,verified,HERE,OUT,hashfile
from .audit import pm,setup,file,prediction
from .compare import methods


def main():
    _,p=setup()
    files=read('views')
    checked=0
    changed=0
    worst=0.
    for job in pm.jobs():
        w=verified(file(job,'sparse'),files)
        data=prediction(job,p)
        expected=methods(w,data)['zone']
        live=ZoneLive()
        actual=np.asarray([live.step(recent_frames(w,W_KEYS,i),recent_frames(data,D_KEYS,i))[0]
                           for i in range(len(expected))])
        np.testing.assert_allclose(actual,expected,atol=1.e-5,rtol=0.)
        checked+=len(actual)
        changed+=int((np.linalg.norm(actual-w['route'],axis=1)>1.e-5).sum())
        worst=max(worst,float(np.max(np.linalg.norm(actual-expected,axis=1))))
    result=dict(checked=checked,changed=changed,worst=worst,mode='sparse',
                source={k:hashfile(HERE/(k+'.py')) for k in ('zone_live','zone_test','rejoin','steer')})
    print(result,flush=True)
    (OUT/'zone-live.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
