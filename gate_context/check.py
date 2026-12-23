"""Map-derived paired trials, never a measurement of device accuracy."""
import argparse
from collections import Counter, defaultdict
import json
from math import cos, sin, pi, hypot, ceil
import os
from pathlib import Path
import subprocess

from stationmap.adapter import _floor
from station_passages.assets import read_lines, _validate
from station_passages.check import HERE as OLD, hashes, require, source
from .progress import Bank, Crossing, Tracker

HERE = Path(__file__).resolve().parent
RADII = (0.,.5,1.,3.,5.)
DIR = ('E','NE','N','NW','W','SW','S','SE')
STEP = .5


def version():
    return hashes(HERE,('banks.mjs','progress.py','__init__.py','check.py','../station_passages/report.json'))


def load(root):
    ref=json.loads((OLD/'report.json').read_text(encoding='utf8'))
    require(ref['source']==source(root))
    lines,_,pc=read_lines(root,'gangnam')
    require(ref['sites']['gangnam']['pc']==pc)
    env=os.environ.copy()
    env.pop('NODE_OPTIONS',None)
    env['NODE_DISABLE_COMPILE_CACHE']='1'
    process=subprocess.run(['node',str(HERE/'banks.mjs')],cwd=root,env=env,capture_output=True,
                           input=b'bank-membership-v1',timeout=40)
    require(process.returncode==0)
    _validate(root.resolve(),pc['files'])
    groups=json.loads(process.stdout)
    lanes=[l for l in lines if l.kind=='gate']
    endpoints={k:p for l in lanes for k,p in [(l.a,l.points[0]),(l.b,l.points[1])]}
    incoming={l.b:l for l in lines if l.kind=='walk' and not l.both and l.b in endpoints}
    outgoing={l.a:l for l in lines if l.kind=='walk' and not l.both and l.a in endpoints}
    require(len(endpoints)==len(incoming)==len(outgoing)==72 and len(groups)==11)
    banks, paths = [], []
    for i,group in enumerate(groups):
        ab=[]
        for floor,a,b,w in group:
            level=_floor(floor)
            u,v=('mouth',level,tuple(a)),('mouth',level,tuple(b))
            p,q=endpoints[u],endpoints[v]
            ab.append((p,q))
            for x,y,d in [(u,v,1),(v,u,-1)]:
                paths.append((incoming[x].points,outgoing[y].points,level,Crossing(i,d)))
        def mean(k,j):
            return sum(pair[k][j] for pair in ab)/len(ab)
        x,y=mean(0,0),mean(0,1)
        dx,dy=mean(1,0)-x,mean(1,1)-y
        length=hypot(dx,dy)
        require(length>2*STEP and all(g[-1]==w for g in group))
        offsets=[((p[1]-y)*dx-(p[0]-x)*dy)/length for p,q in ab]
        # Span between outer lane centres plus one lane aperture in nominal map metres.
        banks.append(Bank(level,x+dx/2,y+dy/2,dx/length,dy/length,length/2,
                          max(offsets)-min(offsets)+w))
    require(len(paths)==72)
    return banks,paths


def sample(points):
    yield tuple(points[0][:2])
    for a,b in zip(points,points[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        n=max(1,ceil(hypot(dx,dy)/STEP))
        for j in range(1,n+1):
            yield (a[0]+dx*j/n,a[1]+dy*j/n)


def observations(before,after):
    # Resample long approaches by arc length while retaining both mouths.
    def approach(points):
        path=[points[0][:2]]
        remaining=STEP
        for p,q in zip(points,points[1:]):
            dx,dy=q[0]-p[0],q[1]-p[1]
            length=hypot(dx,dy)
            while remaining<length:
                path.append((p[0]+dx*remaining/length,p[1]+dy*remaining/length))
                remaining+=STEP
            remaining-=length
        path.append(points[-1][:2])
        return path
    entry, leave = approach(before),approach(after)
    a,b=entry[-1],leave[0]
    middle=[(u+v)/2 for u,v in zip(a,b)]
    first=list(sample((a,middle)))
    second=list(sample((middle,b)))
    full=entry+first[1:]+second[1:]+leave[1:]
    # Last observed point short of the centre, then retrace the approach.
    back=entry+first[1:-1]
    return full, back+back[-2::-1], len(entry)+len(first)-2


def score(banks,points,floor,delta,expected,midpoint):
    tracker=Tracker(banks)
    found=[]
    ambiguous=False
    for j,(x,y) in enumerate(points):
        crossing=tracker.tick((x+delta[0],y+delta[1],floor))
        ambiguous|=tracker.ambiguous
        if crossing is not None:
            found.append((j,crossing))
    labels=[c for _,c in found]
    stats=Counter(cases=1,none=int(not labels),overlap=int(ambiguous),
                  duplicate=int(len(labels)>1),events=len(labels),
                  other_bank=int(any(c.bank!=expected.bank for c in labels)),
                  opposite=int(any(c.bank==expected.bank and c.direction!=expected.direction for c in labels)))
    if midpoint is None:
        stats['false_alarm']=int(bool(labels))
    else:
        early=bool(found and found[0][0]<midpoint)
        stats['early']=int(early)
        stats['correct']=int(labels==[expected] and not early)
        stats['incorrect_event']=int(bool(labels) and not stats['correct'])
    return stats


def run(root):
    banks,paths=load(root)
    tracks=[(*observations(a,b),f,label) for a,b,f,label in paths]
    results={}
    for radius in RADII:
        total=defaultdict(Counter)
        by_direction={}
        for i,direction in enumerate(DIR):
            delta=radius*cos(i*pi/4),radius*sin(i*pi/4)
            group=defaultdict(Counter)
            for forward,back,mid,f,label in tracks:
                group['through'].update(score(banks,forward,f,delta,label,mid))
                group['return'].update(score(banks,back,f,delta,label,None))
            for kind,stats in group.items():
                require(stats['cases']==72)
                if kind=='through':
                    require(stats['correct']+stats['incorrect_event']+stats['none']==72)
                else:
                    require(stats['false_alarm']+stats['none']==72)
                total[kind].update(stats)
            by_direction[direction]=dict(group)
        results[str(radius)] = dict(total=dict(total),by_direction=by_direction)
        print(radius,dict(total),flush=True)
    return dict(banks=len(banks),directions=len(paths),interval_upper_m=STEP,
                trials=len(paths)*len(DIR)*len(RADII)*2,offsets=results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    before=version()
    result=run(args.root)
    require(before==version())
    if args.record:
        with (HERE/'report.json').open('x',encoding='utf8',newline='\n') as f:
            json.dump(dict(source=before,**result),f,indent=2)
            f.write('\n')


if __name__=='__main__':
    main()
