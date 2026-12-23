"""Geometry-only Gangnam regression. Never output single fixes or route labels."""
from collections import Counter, defaultdict
from itertools import accumulate
import argparse
from bisect import bisect_right
import json
from math import ceil, dist
from pathlib import Path

from .assets import read_lines
from .check import HERE, hashes, require, source
from .graph import PassageMap
from .history import PassageHistory

STEP = .5
BUDGET = .6


def _sample(points, floor, *, exact):
    lengths = list(accumulate((dist(p, q) for p, q in zip(points, points[1:])), initial=0.))
    total = lengths[-1]
    require(total > 0)
    count = ceil(total/STEP)
    for j in range(count):
        at = total*j/count if exact else j*STEP
        k = bisect_right(lengths, at)-1
        t = (at-lengths[k])/(lengths[k+1]-lengths[k])
        p, q = points[k:k+2]
        yield at, (p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1]), floor)
    yield total, (*points[-1][:2], floor)


def _sequence(before, gate, after, exact):
    f = gate.start
    if exact:
        for i, section in enumerate((before, gate, after)):
            for k, (distance, p) in enumerate(_sample(section.points, f, exact=True)):
                if not i or k > 0:
                    yield i, p
    else:
        points = [*before.points, *gate.points[1:], *after.points[1:]]
        for at, p in _sample(points, f, exact=False):
            yield (0 if at<before.length else 1 if at<before.length+gate.length else 2), p


def _replay(graph, closed, sequence, expected):
    live = PassageHistory(graph)
    control = PassageHistory(closed)
    snapshots = {}
    seen, bad, bypass, broken, wrong_branch = False, False, False, False, False
    part, continuous, first_after = 0, True, None
    for i, point in sequence:
        current = live.tick(point, BUDGET)
        off = control.tick(point, BUDGET)
        part += 1
        continuous &= off.hypotheses > 0 and (part == 1 or off.reason != 'start')
        snapshots[i] = current
        if i == 2 and first_after is None:
            first_after = current
        broken |= not current.hypotheses or (part > 1 and current.reason == 'start')
        # The expected direction is used only after both predictions, never to pick a state.
        labels = {proof for _, _, proof in live._states if proof is not None}
        wrong_branch |= bool(labels - {expected})
        bypass |= off.status=='crossed' or bool(any(p is not None for _, _, p in control._states))
        if current.status == 'crossed':
            bad |= i == 0 or labels != {expected}
            seen = True
    return Counter(cases=1, ticks=part, entry_unique=int(snapshots[0].hypotheses==1),
                   exit_crossed=int(snapshots[1].status=='crossed'),
                   first_after_crossed=int(first_after.status=='crossed'),
                   final_gate_consensus=int({p for _, _, p in live._states}=={expected}),
                   final_crossed=int(snapshots[2].status=='crossed'),
                   any_crossed=int(seen), wrong_confirmation=int(bad),
                   other_gate_hypothesis=int(wrong_branch), interrupted=int(broken),
                   deleted_gate_crossed=int(bypass),deleted_graph_continuous=int(continuous))


def inspect(root):
    ref = json.loads((HERE/'report.json').read_text(encoding='utf8'))
    require(ref['source']==source(root))
    lines, _, pc = read_lines(root,'gangnam')
    require(pc==ref['sites']['gangnam']['pc'])
    graph = PassageMap(lines)
    closed = PassageMap(row for row in lines if row.kind!='gate')
    gates = [row for row in lines if row.kind=='gate']
    inbound, outbound = defaultdict(list), defaultdict(list)
    for row in lines:
        if row.kind=='walk' and not row.both:
            inbound[row.b].append(row)
            outbound[row.a].append(row)
    report = {name:defaultdict(Counter) for name in ('mouths', 'regular')}
    for gate in gates:
        a, b = (*gate.points[0][:2],gate.start), (*gate.points[-1][:2],gate.end)
        static = graph.check(a,b,gate.length+.102)
        require(static.possible or static.reason=='ambiguous')
        group = 'previously_ambiguous' if static.possible is None else 'previously_unique'
        require(gate.both)
        for x, y in ((gate.a,gate.b),(gate.b,gate.a)):
            before, = inbound[x]
            after, = outbound[y]
            ordered = gate if x==gate.a else type(gate)(x,y,gate.end,gate.start,gate.points[::-1],'gate')
            require(before.points[-1]==ordered.points[0] and after.points[0]==ordered.points[-1])
            expected = graph._nodes[x], graph._nodes[y]
            for name in report:
                sequence = _sequence(before,ordered,after,name=='mouths')
                result = _replay(graph,closed,sequence,expected)
                report[name]['all'].update(result)
                report[name][group].update(result)
    for values in report.values():
        require(values['all']['cases']==72 and values['previously_ambiguous']['cases']==4)
    require(ref['source']==source(root))
    return dict(sites=1,lanes=len(gates),spacing_m=STEP,budget_m=BUDGET,simulation=report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    py = ('history.py','history_check.py','report.json')
    before = hashes(HERE,py)
    result = inspect(args.root)
    require(before==hashes(HERE,py))
    if args.record:
        with (HERE/'history.json').open('x',encoding='utf8',newline='\n') as out:
            json.dump(dict(source=before,**result),out,indent=2)
            out.write('\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
