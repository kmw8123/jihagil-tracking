"""Paired comparison against the exact prior diagnostics, with unchanged development inputs."""
from pathlib import Path
import json
import sys
import subprocess
from threadpoolctl import threadpool_limits
from lift_inertial import review,run as original
from lift_inertial.signals import require
from . import timing,trace,run
from .activities import packets

HERE=run.HERE
REPORT=HERE/'aligned.json'


def pin():
    return {p:review.stamp(HERE/p) for p in ('align.py','align_eval.mjs','aligned.mjs','ALIGN_PLAN.md',
                'report.json','trace.json','timing.json')}


def verify(doc):
    trace.verify(review.read(trace.REPORT))
    previous=review.read(timing.REPORT)
    maps=review.read(run.REPORT)
    require(doc['source']==pin() and doc['alarm_digest']==maps['alarm_digest'] and
            doc['field_walks']==0 and not doc['station_accuracy'] and doc['synthetic_positions'],'Scope')
    require(doc['perStation']=={name:row['links'] for name,row in maps['stats'].items()},'Maps')
    base=doc['outcomes']['baseline']
    for key in ('ideal','fraction','offset','carry'):
        require(base[key]==previous[key],'Baseline condition changed')
    require(doc['map']['baseline']['mixed']==maps['total']['mixedArrived'],'Map baseline changed')
    for policy in ('baseline','retain','guarded'):
        v=doc['outcomes'][policy]
        require(sum(v['ideal'].values())==250 and v['ideal']['n']==125 and
                v['other']==dict(n=818,erroneous=0),'Same cohort')
        for data in (v['carry'],v['falseEarly']):
            for r in data.values():
                require(r['n']==114 and r['opens']==r['pressure']+r['inertial'],'Control cohort')
        for key,r in v['offset'].items():
            require(r['sourceObserved']<=r['extendPositions']<=125-r['noSignal']-r['preStart'] and
                    r['extendPositions']==r['pressureExtended']+r['inertialExtended'] and
                    r['noSignal']==12 and r['n']==125,'Offset cohort')
        require(all(0<=n<=maps['total']['links'] for n in doc['map'][policy].values()),'Link counts')


def evaluate(app):
    before=pin()
    with threadpool_limits(limits=1):
        data=packets()
    base=review.read(run.REPORT)
    require(data['digest']==base['alarm_digest'],'Aligned inputs')
    data.update(up=base['total']['up'],down=base['total']['down'])
    print('Comparing map controls',flush=True)
    proc=subprocess.run(['node',str(HERE/'align_eval.mjs'),str(Path(app).resolve())],
           input=json.dumps(data).encode('ascii'),stdout=subprocess.PIPE,check=True)
    doc=json.loads(proc.stdout.decode('utf8').splitlines()[-1])
    doc.update(source=before,alarm_digest=data['digest'],field_walks=0,
               station_accuracy=False,synthetic_positions=True)
    verify(doc)
    original.save(REPORT,doc)
    for name,o in doc['outcomes'].items():
        print(name,o['ideal'],doc['map'][name],o['carry']['short2'],o['falseEarly'])
        print({k:v['sourceObserved'] for k,v in o['offset'].items()})


if __name__=='__main__':
    evaluate(sys.argv[1])
