"""Run static app checks and artificial probes. Only aggregate counts leave RAM."""
from collections import Counter
from hashlib import sha256
import json
from math import dist, hypot
import os
from pathlib import Path
import subprocess
import sys

from station_context import load_links
from station_passages import assets
from station_stream.check import hashes
from .local import Local

HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent/'station-guide'
OUT = HERE/'aggregate.json'


def require(test):
    if not test:
        raise ValueError('Unexpected app evidence or regression')


def version():
    names = ('PLAN.md __init__.py audit.py local.py proof.mjs ../station_passages/pc.mjs '
             '../station_passages/graph.py ../station_passages/assets.py ../station_context/links.py '
             '../station_passages/report.json ../stationmap/projection.py ../stationmap/adapter.py '
             '../station_stream/check.py')
    return {f:sha256((HERE/f).read_bytes()).hexdigest() for f in names.split()}


def signature(root):
    report = json.loads((assets.HERE/'report.json').read_text('utf8'))
    ref = report['source']
    require(hashes(assets.HERE,ref['python']) == ref['python'])
    app = {k:v for k,v in ref['app'].items() if 'wangsimni' not in k}
    require(hashes(root,app) == app)
    files = report['sites']['gangnam']['pc']['files']
    assets._validate(root, files)
    return dict(pc_files=len(files), pc_hash=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                interchange=hashes(root,['src/domain/interchange.ts'])['src/domain/interchange.ts'],
                map_hash=sha256(json.dumps(app,sort_keys=True).encode()).hexdigest())


def proofs(root):
    signature(root)
    env = dict(os.environ, NODE_DISABLE_COMPILE_CACHE='1')
    env.pop('NODE_OPTIONS',None)
    proc = subprocess.run(['node',str(HERE/'proof.mjs')],cwd=root,env=env,
                          capture_output=True,timeout=240)
    require(proc.returncode==0)
    return json.loads(proc.stdout)


def local_map(root, site, masks=None):
    root = Path(root).resolve()
    require(site in ('gangnam','ddp'))
    if masks is None:
        masks = proofs(root)
    lines, _, pc = assets.read_lines(root,site)
    check = masks[site]
    if pc:
        require(len(check)+pc['stats']['excluded_walk']==2050)
    else:
        require(len(check)==106)
    return Local(lines,check), lines, pc


def probe(local):
    counts = Counter()
    for line in local.lines:
        # One reproducible interior start in the longest span per accepted direction.
        a,b = max(zip(line.points,line.points[1:]),key=lambda ab:dist(ab[0][:2],ab[1][:2]))
        for u,v in [(a,b)]+([(b,a)] if line.both else []):
            length = dist(u[:2],v[:2])
            counts['directions'] += 1
            if length < .5:
                counts['short'] += 1
                continue
            step = min(2.,length*.5)
            dx,dy = ((v[k]-u[k])*step/length for k in range(2))
            start = tuple(u[k]+.25*(v[k]-u[k]) for k in range(2))+(line.start,)
            target = (start[0]+dx,start[1]+dy)
            limit = step*dist(u,v)/length+.01
            if limit>12:
                counts['steep'] += 1
                continue
            counts['locations'] += 1
            move = dx,dy
            result = local.propose(start,move,limit,move)
            counts[result.status] += 1
            require(not local.propose(start,move,limit,(-dx,-dy)).choices)
            require(not local.propose((*start[:2],100),move,limit,move).choices)
            restricted = local.propose(start,move,step*.5,move)
            require(all(x.length <= step*.5+1e-8 and dist(x.end[:2],target)>.2*step
                        for x in restricted.choices))
            if result.choices:
                require(all(x.end[2]==line.start and x.length<=limit+1e-8 for x in result.choices))
                require(dist(result.choices[0].end[:2],target)<1e-6)
                counts['reproduced'] += 1
    return counts


def boundaries(local, lines):
    stats = Counter()
    for line in lines:
        if line.kind in ('walk','join'):
            continue
        category = 'gate' if line.kind=='gate' else 'facility'
        stats[category+'_edges'] += 1
        for sign in (1,-1):
            a,b = line.points[::sign][0],line.points[::sign][-1]
            level,other = (line.start,line.end) if sign==1 else (line.end,line.start)
            delta = b[0]-a[0],b[1]-a[1]
            # Pure vertical tests still use a nonzero horizontal query.
            if hypot(*delta)<.05:
                delta = (.5,0.)
            start = *a[:2],level
            r = local.propose(start,delta,min(12.,dist(a,b)+.01),delta)
            stats[category+'_attempts'] += 1
            stats[category+'_other_options'] += int(bool(r.choices))
            for candidate in r.choices:
                require(candidate.end[2]==level)
                if other==level:
                    require(dist(candidate.end[:2],b[:2])>1e-6)
        if category=='gate':
            a,b = line.points[0],line.points[-1]
            midpoint = tuple((x+y)*.5 for x,y in zip(a[:2],b[:2]))+(line.start,)
            require(not local.propose(midpoint,(.5,0.),1.).choices)
            stats['gate_midpoints'] += 1
    return stats


def examine(root, site, masks):
    local,lines,pc = local_map(root,site,masks)
    checks = masks[site]
    accepted = Counter(sum(pair) for pair in checks)
    approaches = sum(x.kind=='walk' and not x.both for x in lines)
    projected = probe(local)
    barriers = boundaries(local,lines)
    require(projected['directions']==2*accepted[2]+accepted[1]+approaches)
    require(projected['reproduced']==projected['proposed']>0)
    return dict(plain_walks=len(checks), excluded_fare=pc['stats']['excluded_walk'] if pc else 0,
                both=accepted[2], one=accepted[1], neither=accepted[0], approaches=approaches,
                cross_level_links=len(load_links(root,site)), tests=projected,boundaries=barriers)


def main(root):
    root = Path(root).resolve()
    src,app = version(),signature(root)
    masks = proofs(root)
    results = {}
    for site in ('ddp','gangnam'):
        results[site] = examine(root,site,masks)
        print(site,results[site],flush=True)
    require(src==version() and app==signature(root))
    detail = masks['diagnostics']
    for key,multiplier in [('one',1),('neither',2)]:
        require(sum(r['n'] for r in detail[key].values())==multiplier*results['gangnam'][key])
    report = dict(source=src,app=app,sites=results,gangnam_failed_directions=detail)
    if OUT.exists():
        prior = json.loads(OUT.read_text('utf8'))
        if prior==report:
            return
        require('--extend' in sys.argv and prior['sites']==results and prior['app']==app
                and 'gangnam_failed_directions' not in prior)
        with OUT.open('w',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else APP)
