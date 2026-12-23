"""Directed local expansion from an already registered EN/floor position."""
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from math import dist, hypot

from station_passages.graph import PassageMap, _number, _point


@dataclass(frozen=True)
class Candidate:
    end: tuple
    length: float
    via: tuple  # ordered EN + model height; a straight chord can cut a corner
    heading: tuple
    error: float


@dataclass(frozen=True)
class Result:
    status: str
    choices: tuple = ()


def hint(x):
    try:
        a,b = x
    except (ValueError,TypeError):
        return None
    if not (_number(a) and _number(b) and _number(hypot(a,b))) or hypot(a,b)<.05:
        return None
    return a/hypot(a,b),b/hypot(a,b)


def direction(a,b):
    return a[0]*b[0]+a[1]*b[1]


def verified(lines, checks):
    """A mask pair is per plain walk. PC approaches already have a directed proof."""
    kept = []
    decisions = iter(checks)
    for line in lines:
        if line.kind != 'walk':
            continue
        if not line.both:
            # Only the trusted PC gate approach extractor produces these.
            ends = (line.a,line.b)
            if not any(isinstance(x,tuple) and x[0]=='mouth' for x in ends):
                raise ValueError('Unexpected unverified direction')
            kept.append(line)
            continue
        mask = next(decisions,None)
        if not isinstance(mask,list) or len(mask)!=2 or any(type(x) is not bool for x in mask):
            raise ValueError('Missing directional proof')
        forward,backward = mask
        if forward:
            kept.append(replace(line,both=backward))
        elif backward:
            kept.append(replace(line,a=line.b,b=line.a,points=line.points[::-1],
                                via_ids=line.via_ids[::-1],both=False))
    if list(decisions):
        raise ValueError('Extra directional proof')
    return kept


class Local:
    """Retain the complete graph for ambiguity checks only, never expand on it."""
    def __init__(self, lines, checks):
        self.complete = PassageMap(lines)
        self.lines = verified(lines,checks)
        self.walk = PassageMap(self.lines)
        self.stops = {self.walk._nodes[node] for line in lines if line.kind not in ('walk','join')
                      for node in (line.a,line.b) if node in self.walk._nodes}

    def propose(self, start, delta, budget_m, previous=None):
        """No inferred reattachment. Start must be a unique on-map point."""
        if not _number(budget_m) or not 0 <= budget_m <= 12:
            raise ValueError('Local range is 0 to 12 metres')
        p = _point(start)
        heading = hint(delta)
        prior = None if previous is None else hint(previous)
        if p is None or heading is None or (previous is not None and prior is None):
            return Result('invalid_or_still')
        if prior and direction(prior,heading)<.5-1e-10:
            return Result('turn')
        for graph in (self.complete,self.walk):
            locations = graph._locations(p,1e-7)
            if len(locations)!=1:
                return Result('ambiguous' if locations else 'unsupported')
        ((a,b),(ratio,error)), = locations.items()
        xyz = lambda i:self.walk._positions[i][0]
        start_xyz = tuple(x+ratio*(y-x) for x,y in zip(xyz(a),xyz(b)))
        goal = (p[0]+delta[0],p[1]+delta[1])
        frontier, visited, choices = [],set(),{}

        def edge(left, right, spent, via, source):
            end = xyz(right)
            diff = tuple(y-x for x,y in zip(left,end))
            horizontal = hypot(*diff[:2])
            cost = dist(left,end)
            if horizontal <= 1e-10 or spent >= budget_m:
                return
            unit = (diff[0]/horizontal,diff[1]/horizontal)
            if direction(unit,heading)<.5-1e-10 or (prior and direction(unit,prior)<.5-1e-10):
                return
            if len(via)>1:
                x,y = left[0]-via[-2][0],left[1]-via[-2][1]
                if direction(unit,(x,y)) < (.5-1e-10)*hypot(x,y):
                    return
            ratio = min(1.,(budget_m-spent)/cost,
                        max(0.,direction((goal[0]-left[0],goal[1]-left[1]),unit)/horizontal))
            if ratio > 0:
                q = tuple(x+ratio*y for x,y in zip(left,diff))
                length = spent+ratio*cost
                movement = hint((q[0]-p[0],q[1]-p[1]))
                if movement and direction(movement,heading)>=.5-1e-8 and (
                        not prior or direction(movement,prior)>=.5-1e-8):
                    key = (*q[:2],p[2])
                    candidate = Candidate(key,length,via+(q,),unit,dist(goal,q[:2]))
                    if key not in choices or length < choices[key].length:
                        choices[key] = candidate
            if spent+cost < budget_m and right not in self.stops and (source,right) not in visited:
                heappush(frontier,(spent+cost,source,right,via+(end,)))

        if a==b:
            heappush(frontier,(error,-1,a,(start_xyz,)))
        else:
            for left,right in ((a,b),(b,a)):
                if any(j==right for j,*_ in self.walk._adj[left]):
                    edge(start_xyz,right,error,(start_xyz,),left)
        while frontier:
            spent,source,node,via = heappop(frontier)
            if (source,node) in visited:
                continue
            visited.add((source,node))
            for target,_,gate,floor in self.walk._adj[node]:
                if gate or floor:
                    raise ValueError('Unexpected boundary')
                edge(xyz(node),target,spent,via,node)
        ordered = sorted(choices.values(),key=lambda c:(c.error,c.length,c.end))
        return Result('proposed' if ordered else 'no_support',tuple(ordered[:8]))
