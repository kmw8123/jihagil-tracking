"""Private AICOS clocks are piped to a local Node process. Publish counts only."""
from pathlib import Path
import json
import subprocess
import sys
from threadpoolctl import threadpool_limits
from lift_inertial import review,run as old
from lift_inertial.signals import require
from lift_causal import compare
from .activities import packets

HERE=Path(__file__).parent.resolve()
REPORT=HERE/'report.json'


def stamp():
    names=('PLAN.md','run.py','activities.py','adapter.mjs','replay.mjs','../lift_causal/portable.json',
           '../lift_link/catalog.mjs','../lift_link/bridge.mjs','../station_system/tracking.mjs',
           '../station_system/source.mjs','../station_system/inventory.mjs','../station_system/gangnam.mjs',
           '../temporal_vote/time.json','../temporal_input/stream.mjs')
    return {k:review.stamp(HERE/k) for k in names}


def verify(doc):
    compare.verify(review.read(compare.REPORT))
    require(stamp()==doc['source'] and doc['field_walks']==0 and doc['synthetic_positions']
            and doc['real_activity_clocks']==943 and not doc['station_accuracy'],'Origin')
    t=doc['total']
    stats=doc['stats']
    require(t['stations']==len(stats)==105 and t['covered']==sum(s['links']>0 for s in stats.values()),
            'Catalog')
    for k,v in t.items():
        if k not in ('stations','covered'):
            require(v==sum(s[k] for s in stats.values()),'Total coverage')
    seen=t['links']-t['unavailable']
    require(t['up']+t['down']==seen==t['mixedArrived']+t['mixedHeld']+t['mixedWrong'] and
            max(t['pressure'],t['inertial'])<=seen and t['blocked']==len(doc['controls'])*seen,'Control')
    all_rows=doc['all']
    for k,n in [('up',61),('down',64),('stationary',818),('catalog',seen)]:
        row=all_rows[k]
        for field in ('pressure','combined'):
            f=row[field]
            require(n==f['n']==f['arrived']+f['wrong']+f['held'],'Per-activity accounting')
        require(row['pressure']['arrived']+row['recovered']-row['lost']==row['combined']['arrived'],
                'Paired comparison')
        if k!='stationary':
            require(row['combined']['held']==row['noMotion']+row['noMatch']+row['timingOrGeometry'],
                    'Hold reason')
    require(t['mixedArrived']==all_rows['catalog']['combined']['arrived'],'Map activity count')


def replay(app):
    source=stamp()
    with threadpool_limits(limits=1):
        material=packets()
    print('Reading live PC catalog',flush=True)
    proc=subprocess.run(['node',str(HERE/'replay.mjs'),str(Path(app).resolve())],
        input=json.dumps(material,allow_nan=False).encode('ascii'),stdout=subprocess.PIPE,check=True)
    trial=json.loads(proc.stdout.decode('utf8').splitlines()[-1])
    doc=dict(source=source,field_walks=0,synthetic_positions=True,real_activity_clocks=943,
             station_accuracy=False,alarm_digest=material['digest'],**trial)
    verify(doc)
    return doc


if __name__=='__main__':
    doc=replay(sys.argv[1])
    old.save(REPORT,doc)
    print(doc['total'],doc['all'])
