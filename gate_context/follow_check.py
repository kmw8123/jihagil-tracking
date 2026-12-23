"""Paired delayed-vs-raw events. Labels are used only after tracker.tick."""
from collections import Counter
import argparse
from math import pi,cos,sin
import json
from pathlib import Path
from .check import HERE, DIR, RADII, observations, load, hashes, require, version
from .follow import Follow


def score(banks,points,floor,delta,expected,mid):
    t=Follow(banks)
    raw, confirmed=[],[]
    for k,(x,y) in enumerate(points):
        event=t.tick((x+delta[0],y+delta[1],floor))
        if t.proposal:
            raw.append((k,t.proposal))
        if event:
            confirmed.append((k,event,t.wait))
    def correct(events):
        return bool(mid is not None and len(events)==1 and events[0][1]==expected and events[0][0]>=mid)
    before, after = correct(raw),correct(confirmed)
    wait=sum(r[2] for r in confirmed)
    counts=Counter(cases=1,raw_events=len(raw),raw_none=int(not raw),events=len(confirmed),
                   none=int(not confirmed),duplicate=int(len(confirmed)>1),
                   pending_end=int(t.pending is not None),wait_ticks=wait,
                   other_bank=int(any(c.bank!=expected.bank for _,c,_ in confirmed)),
                   opposite=int(any(c.bank==expected.bank and c.direction!=expected.direction
                                    for _,c,_ in confirmed)))
    counts.update(t.counts)
    if mid is None:
        counts.update(raw_false_alarm=int(bool(raw)),false_alarm=int(bool(confirmed)),
                      removed=int(bool(raw) and not confirmed),new_alarm=int(bool(confirmed) and not raw))
    else:
        counts.update(raw_correct=int(before),correct=int(after),lost=int(before and not after),
                      gained=int(after and not before),incorrect=int(bool(confirmed) and not after),
                      early=int(bool(confirmed) and confirmed[0][0]<mid))
    return counts


def run(root):
    report=json.loads((HERE/'report.json').read_text(encoding='utf8'))
    require(report['source']==version())
    banks,paths=load(root)
    trips=[(*observations(a,b),f,label) for a,b,f,label in paths]
    result={}
    for rotation in (0.,22.5):
        block={}
        for radius in RADII:
            pos,neg=Counter(),Counter()
            for i,direction in enumerate(DIR):
                a=pi*i/4+rotation*pi/180
                delta=radius*cos(a),radius*sin(a)
                p,n=Counter(),Counter()
                for forward,back,mid,f,label in trips:
                    p.update(score(banks,forward,f,delta,label,mid))
                    n.update(score(banks,back,f,delta,label,None))
                if not rotation:
                    old=report['offsets'][str(radius)]['by_direction'][direction]
                    require(old['through']['correct']==p['raw_correct'] and
                            old['return']['false_alarm']==n['raw_false_alarm'] and
                            old['through']['events']==p['raw_events'] and old['return']['events']==n['raw_events'])
                pos.update(p)
                neg.update(n)
            require(pos['cases']==neg['cases']==576)
            block[str(radius)]={'through':dict(pos),'return':dict(neg)}
            print(rotation,radius,'positive:',*[pos[k] for k in
                  ('raw_correct','correct','lost','gained','none','incorrect','early','pending_end')],
                  'negative:',neg['raw_false_alarm'],neg['false_alarm'],flush=True)
        result[str(rotation)]=block
    return result


def fingerprint():
    return version()|hashes(HERE,('follow.py','follow_check.py','report.json'))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--record',action='store_true')
    args=ap.parse_args()
    before=fingerprint()
    result=run(args.root)
    require(fingerprint()==before)
    if args.record:
        with (HERE/'follow.json').open('x',encoding='utf8',newline='\n') as out:
            json.dump(dict(source=before,rotations=result),out,indent=2)
            out.write('\n')


if __name__=='__main__':
    main()
