"""Replay frozen development streams once, then assess after the two signatures."""
import json
from hashlib import sha256
from pathlib import Path
from subprocess import Popen, PIPE

from lift_inertial import review, run
from lift_inertial.signals import require
from vertical_feed import study

HERE = Path(__file__).resolve().parent


def sources():
    return {p:review.stamp(HERE/p) for p in ('PLAN.md','live.mjs','replay.mjs','trial.py',
            '../vertical_feed/lock.json','../vertical_feed/report.json')}


def project():
    old = review.read(study.HERE/'lock.json')
    require(study.provenance() == old['source'], 'Reference sources changed')
    pinned = sources()
    walks, reference = study.predict()
    require(reference == old, 'Changed callback replay')
    result = {}
    digest = sha256()
    with Popen(['node', str(HERE/'replay.mjs')], stdin=PIPE, stdout=PIPE,
               text=True, encoding='ascii') as child:
        try:
            for k, stream in walks.items():
                data = [[t, b, y, lift] for t, b, y, _, lift in stream]
                child.stdin.write(json.dumps(data, allow_nan=False)+'\n')
                child.stdin.flush()
                line = child.stdout.readline()
                require(bool(line), 'Runtime failed')
                digest.update(line.strip().encode('ascii'))
                values = json.loads(line)
                require(len(values)==len(stream) and all(len(v)==3 and
                        all(x in (0,-1,1) for x in v) for v in values), 'Result contract')
                result[k] = values
        finally:
            child.stdin.close()
            child.wait(timeout=60)
            child.stdout.close()
        require(child.returncode==0 and sources()==pinned,'Code or pipe error')
    seal = dict(source=pinned, original=old['digest'], candidate=digest.hexdigest(),
                streams=len(result), frames=sum(map(len,result.values())),
                prefixChecks=len(result), halfFrameChecks=len(result))
    run.save(HERE/'lock.json', seal)
    return walks, result, seal


if __name__=='__main__':
    raw, new, seal = project()
    from .measure import report
    report(raw, new, seal)
