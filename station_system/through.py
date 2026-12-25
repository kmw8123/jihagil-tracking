"""Aggregate the local paired-door and PC animation regressions, no per-user traces."""
from pathlib import Path
import argparse
import hashlib
import json
import math

def check(cond,scope):
    if not cond:raise ValueError(scope)


def read(p):
    return json.loads(p.read_text('utf-8-sig'))


def normalized(p):
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def profile(old,new):
    check(old['conditional'] and new['conditional'] and not old['public'] and not new['public'],'study scope')
    check(old['accessibleRoutes']==new['accessibleRoutes']==0 and old['usesStairsBeforeB4'] and new['usesStairsBeforeB4'],'paid segment')
    check(not old['aligned'] and new['aligned'] and old['otherApproach']==new['otherApproach'],'same comparison')
    check(len(old['otherApproach'])==4 and {e['exit'] for e in old['otherApproach']}=={'4','5'},'other end')
    keys=set()
    for a,b in zip(old['rows'],new['rows'],strict=True):
        check(all(a[k]==b[k] for k in a if k not in ('maxDelta','drift')),'same route')
        check(a['paid']==1 and a['priorSteps']>0 and a['rides']==1 and a['arrived'],'paid state')
        check(a['frames']==313 and b['maxDelta']<.25 and a['height']==6.2,'timing')
        check(math.isclose(a['drift'],1.97) and b['drift']==0,'drift')
        keys.add((a['exit'],a['next'],a['key']))
    check(len(keys)==len(old['rows'])==84 and len({k[:2] for k in keys})==28,'Jongno groups')
    return dict(trials=84,stairsThenLift=28,otherEnd=4,newAccessible=0,oldHorizontal=1.97,newHorizontal=0)


def report(app):
    base=app/'artifacts/line1/dec25'
    d=base/'through'
    j=base/'jongno3-48'
    motions=read(d/'compare.json')['record']
    replay=read(d/'replay.json')
    check(motions['all']*2==motions['vertical']+motions['unaffected'],'frame rates')
    check(motions['changed']*2==motions['vertical'] and motions['max30']<.42 and motions['max60']<.42,'motion')
    check(motions['eligible']==replay['covered']==len(replay['routes']) and not replay['issues'],'selected routes')
    check(len({(r['name'],r['id'])for r in replay['routes']})==replay['covered'],'duplicate')
    check(all(r['paid']==1 and r['detour'] and r['rides']>=1 for r in replay['routes']),'journey')
    check(sum(r['rides'] for r in replay['routes'])==replay['rides'],'rides')
    check(len({r['name'] for r in replay['routes']})==replay['stations']==motions['changedStations'],'scope')
    h=hashlib.sha256()
    for p in sorted((app/'public/line1-physical').glob('*/walk.json')):
        h.update(p.parent.name.encode())
        h.update(p.read_bytes())
    check(h.hexdigest()==motions['source'],'changed route')
    src={}
    for p in (d/'proposed').iterdir():
        f=app/('src/domain' if p.suffix=='.ts' else 'src/components')/p.name
        check(f.read_bytes()==p.read_bytes(),'changed code')
        src[p.name]=normalized(p)
    check(len(src)==3,'engine files')
    pc=app/'release/StationGuide/resources/app/dist'
    manifest=read(d/'package.json.audit')
    for name,sha in manifest['files'].items():
        check(hashlib.sha256((pc/name).read_bytes()).hexdigest()==sha,'PC file')
    shots=set()
    records={}
    for file in ('single-window.json','survey/single-window.json'):
        rows=read(d/file)
        check(not set(rows).intersection(records),'duplicate window')
        records.update(rows)
    changed={r['name']+'/'+r['id'] for r in replay['routes']}
    check(len(records)==8 and set(records)<=changed,'PC coverage')
    rides=0
    for k,r in records.items():
        check(r['ok'] and r['key']==k and r['build']==manifest['active'] and r['end']['arrived'] and r['end']['paid']==1,'PC outcome')
        check(all(r[p]['pixels']>0 for p in ('start','gate','end')),'character')
        check(r['rideClock']=='60Hz accelerated','time')
        for ride in r['lifts']:
            check(len(ride)==3 and ride[0]['ride']=='ready' and ride[1]['ride']=='moving' and ride[-1]['ride']!='moving','lift frames')
            rides+=1
        for name in r['shots']:
            data=(d/'single-screens'/name).read_bytes()
            check(data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9') and name not in shots,'screens')
            shots.add(name)
    check(len(shots)==3*len(records)+rides,'screenshots')
    controls=read(j/'walk.json')
    check(len(controls['after'])==128 and all(q['paid']==1 and q['detour'] for q in controls['after']),'station regression')
    check(len(controls['probes'])==27 and all(q['reached'] for q in controls['probes']),'flat parts')
    return dict(sources=src,animations={k:v for k,v in motions.items() if k!='source'},directRides=replay['rides'],
        desktop=dict(routes=len(records),rides=rides,screens=len(shots),files=manifest['n']),
        conditional=profile(read(j/'ride.json'),read(j/'aligned.json')),independentStations=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('app',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    dst=Path(__file__).with_name('through.json')
    out=report(args.app)
    if args.write and not dst.exists():
        dst.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n','utf8')
    check(out==read(dst),'aggregate changed')
    print(out)
