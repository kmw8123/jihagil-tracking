"""Trace the actual arming lifecycle for the pre-existing synthetic end scenario."""
import json
import subprocess
from lift_inertial import review,run as original
from lift_inertial.signals import require
from . import timing
from .activities import packets

HERE=timing.HERE
REPORT=HERE/'trace.json'


def pin():
    return {name:review.stamp(HERE/name) for name in ('trace.py','trace.mjs','timing.json')}


def verify(doc):
    baseline=review.read(timing.REPORT)
    timing.verify(baseline)
    r=doc['reasons']
    a=baseline['ideal']
    require(pin()==doc['source'] and doc['digest']==baseline['alarm_digest'] and sum(r.values())==125 and
            r.get('arrived')==a['arrived'] and r.get('no_alarm')==a['noSignal'] and
            r.get('only_opposite')==a['oppositeOnly'] and r.get('arrival_before_alarm')==a['afterLanding']
            and doc['field_walks']==0 and not doc['station_accuracy'],'Trace changes')


if __name__=='__main__':
    data=packets()
    result=subprocess.run(['node',str(HERE/'trace.mjs')],input=json.dumps(data).encode('ascii'),
                          stdout=subprocess.PIPE,check=True)
    doc=dict(source=pin(),digest=data['digest'],reasons=json.loads(result.stdout),
             field_walks=0,station_accuracy=False)
    verify(doc)
    original.save(REPORT,doc)
    print(doc['reasons'])
