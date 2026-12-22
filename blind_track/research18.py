"""Reconstruct the research camera-free display from a 2018 survey and a new sensor stream."""
import re
import numpy as np
from threadpoolctl import threadpool_limits
from heldout_sources import ipin2018
from signal_sequence import train as markers, predict as marker_predict, history
from sequence_match import samples,align,learn,policy
from cross_support import control
from radio_shadow import train as fusion, policy as decision, display
from radio_shadow.survey import Survey
from route_transfer import field,infer,combined,train
from . import lower18,upper18,phone18

SENSORS=re.compile(rb'^(?:ACCE|GYRO|PRES|GNSS|AHRS|MAGN|WIFI|BLE4);[^\r\n]*',re.M)
Unsupported=phone18.Unsupported


def prepare():
    with threadpool_limits(limits=1):
        rows=train.p.train('2018',train.p.ready())
        keys=history.channels(rows)
        return dict(first=lower18.prepare(),
                    points=(keys,history.join([history.marker(w,keys) for w in rows])),
                    landmarks=markers.trained()[1],sequences=align.build(rows,range(len(rows))),
                    ranking=learn.ready()[1],atlas=Survey(rows),selector=fusion.ready()[1],
                    grid=field.build(rows),quality=train.ready()[1],
                    levels=lower18.rec.geo('2018')[0]['levels'])


def support(bank,s,v,w,mode):
    keys,tracks=bank['sequences']
    q=samples.sequence(w,v,s[:,2],keys,mode)
    r=align.search(q,tracks)
    predicted=policy.assess(s,v,r,bank['ranking'])
    a,views,_=policy.choose(s,v,r,predicted)
    landmarks=marker_predict.run(w,v,s[:,2],mode,*bank['points'],bank['landmarks'])
    screen=views['strict']
    d=control.evidence(screen,v,landmarks,a)
    g=control.follow(screen,v,d['goal'],d['trust'],blend=.7,limit=8.,hold=4)
    return g,dict(full_landmark=d['goal'],full_quality=d['conf'],
                  full_route=d['route'],full_score=d['quality'])


def predict_stream(bank,query):
    arms,d,x,aux,packet,mag,valid=lower18.run(bank['first'],query)
    t=d['t']
    inputs=upper18.sensors(t,x['ACCE'],aux['MAGN'])
    np.testing.assert_array_equal(inputs['mag'],mag)
    np.testing.assert_array_equal(inputs['valid'],valid)
    signals=upper18.run(arms,inputs,x['ACCE'],x['GYRO'],aux['MAGN'])
    w=dict(inputs,**packet)
    v=arms['full']['active']
    full,context=support(bank,signals['full'],v,w,'full')
    other,_=support(bank,signals['none'],arms['none']['active'],w,'none')
    decisions=decision.score(full,other,v,bank['atlas'],bank['selector'])
    base=display.choose(full,v,display.read(context,decisions))[0]['gentle']
    r=infer.rank(w,v,base[:,2],bank['grid'],bank['quality'],True)
    view=combined.project(w,dict(s=base,v=v,**r),'research',*bank['points'],not d['pressure'])
    return dict(t=t,start=d['start'],origin=d['origin'],base=base,view=view)


def predict(bank,blob,start=None):
    if start is None:
        first=phone18.LAUNCH.search(blob)
        if first is None:
            raise ValueError('First location missing')
        start=ipin2018.parse(first.group())['POSI'][0]
    start=np.asarray(start,dtype=float)
    if start.shape!=(4,) or not np.isfinite(start).all():
        raise ValueError('Invalid launch')
    if start[3] not in bank['levels']:
        raise Unsupported('Unknown launch level')
    first=('POSI;%.17g;0;%.17g;%.17g;%.17g;\n'%tuple(start)).encode('ascii')
    query=first+b'\n'.join(SENSORS.findall(blob))
    if any(k not in query for k in (b'\nACCE;',b'\nGYRO;')):
        raise Unsupported('Missing inertial signals')
    with threadpool_limits(limits=1):
        return predict_stream(bank,query)
