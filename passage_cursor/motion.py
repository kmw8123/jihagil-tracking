"""Keep graph identities, not just coordinates. The engine never sees a destination."""
from dataclasses import dataclass
from math import dist,hypot
from station_passages.graph import _point,_number
from station_candidates.local import hint,direction

TOL=1.e-7
COS=.5-1.e-10


@dataclass(frozen=True,order=True)
class State:
    u: int
    v: int
    ratio: float

    def xyz(self,graph):
        p=graph._positions[self.u][0]
        q=graph._positions[self.v][0]
        return tuple(x+(y-x)*self.ratio for x,y in zip(p,q))


@dataclass(frozen=True)
class Move:
    state: State
    via: tuple
    heading: tuple
    cost: float
    error: float


def alignment(graph,matches):
    """Common oriented axis in 3-D, without mistaking crossing lines for a junction."""
    axis=None
    place=None
    for (u,v),(ratio,_) in matches.items():
        if u==v:
            return None
        if any(gate or vertical for i,j in ((u,v),(v,u))
               for k,_,gate,vertical in graph._adj.get(i,()) if k==j):
            return None
        a=graph._positions[u][0]
        b=graph._positions[v][0]
        length=dist(a,b)
        ray=tuple((y-x)/length for x,y in zip(a,b))
        here=State(u,v,ratio).xyz(graph)
        if axis is not None and (dist(here,place)>TOL or
                min(dist(axis,ray),dist(axis,tuple(-x for x in ray)))>TOL):
            return None
        axis,place=ray,here
    return axis,place


def register(local,p,consensus):
    all_hits=local.complete._locations(p,TOL)
    legal=local.walk._locations(p,TOL)
    if not all_hits or not legal:
        return (),'unsupported'
    many=len(all_hits)>1 or len(legal)>1
    if many:
        if not consensus:
            return (),'ambiguous'
        shape=alignment(local.complete,all_hits)
        shape2=alignment(local.walk,legal)
        if not shape or not shape2 or dist(shape[1],shape2[1])>TOL:
            return (),'ambiguous'
    states=tuple(sorted(State(a,b,t) for (a,b),(t,_) in legal.items()))
    return states,'shared' if many else 'unique'


def same_path(a,b):
    # A redundant vertex in the middle of a straight segment is harmless; a
    # diverging path returning to the same endpoint is not.
    if abs(a.cost-b.cost)>TOL or dist(a.via[-1],b.via[-1])>TOL:
        return False
    def compact(path):
        points=[]
        for q in path:
            if len(points)>=2:
                u,v=points[-2:]
                d=dist(u,q)
                if d>TOL:
                    r=dist(u,v)/d
                    if r<=1. and dist(v,tuple(x+r*(y-x) for x,y in zip(u,q)))<=TOL:
                        points.pop()
            points.append(q)
        return points
    u,v=compact(a.via),compact(b.via)
    return len(u)==len(v) and all(dist(x,y)<=TOL for x,y in zip(u,v))


def options(local,state,delta,axis,prior,budget):
    graph=local.walk
    origin=state.xyz(graph)
    target=tuple(origin[i]+delta[i] for i in range(2))
    pending=[]
    available=[]
    def extend(left,u,v,spent,path,seen,prev):
        right=graph._positions[v][0]
        dx,dy=right[0]-left[0],right[1]-left[1]
        length=hypot(dx,dy)
        cost=dist(left,right)
        if length<TOL or spent>=budget-TOL or v in seen:
            return
        unit=dx/length,dy/length
        if (direction(axis,unit)<COS or (prior and direction(prior,unit)<COS)
                or (prev and direction(prev,unit)<COS)):
            return
        projection=direction((target[0]-left[0],target[1]-left[1]),unit)
        r=min(1.,(budget-spent)/cost,max(0.,projection/length))
        if r>0.:
            xyz=tuple(x+(y-x)*r for x,y in zip(left,right))
            move=hint((xyz[0]-origin[0],xyz[1]-origin[1]))
            if move and direction(axis,move)>=COS and (not prior or direction(move,prior)>=COS):
                if r==1.:
                    end=State(v,v,0.)
                else:
                    start=graph._positions[u][0]
                    end=State(u,v,dist(start,xyz)/dist(start,right))
                available.append(Move(end,path+(xyz,),unit,spent+r*cost,dist(target,xyz[:2])))
        if spent+cost<budget and v not in local.stops:
            pending.append((v,spent+cost,path+(right,),seen|{v},unit))

    if state.u==state.v:
        pending.append((state.u,0.,(origin,),{state.u},None))
    else:
        for u,v in ((state.u,state.v),(state.v,state.u)):
            if any(j==v for j,*_ in graph._adj.get(u,())):
                extend(origin,u,v,0.,(origin,),{u},None)
    visits=0
    while pending:
        u,spent,path,seen,prev=pending.pop()
        visits+=1
        if visits>1024:
            return (),'too_many'
        for v,_,gate,floor in sorted(graph._adj.get(u,())):
            if gate or floor:
                raise ValueError('Non-walk edge')
            extend(path[-1],u,v,spent,path,seen,prev)
    if not available:
        return (),'no_support'
    available.sort(key=lambda m:(m.error,m.cost,m.state))
    top=available[0]
    tied=[m for m in available if m.error<=top.error+TOL]
    if not all(same_path(top,m) for m in tied):
        return (),'fork'
    return tuple(tied),'ok'


class Cursor:
    """A refused step ends the map session. Only a new explicit start may reset it."""
    def __init__(self,local,start,remember=True,consensus=True):
        self.local=local
        self.point=_point(start)
        if self.point is None:
            raise ValueError('Need a valid registered start')
        self.remember=remember
        self.consensus=consensus
        self.states=()
        self.heading=None
        self.stop=None
        self.terminal=False
        self.first=None

    def reject(self,reason):
        self.stop=reason
        return None

    def step(self,delta,budget):
        if self.stop:
            return None
        if not _number(budget) or not 0<=budget<=12:
            raise ValueError('Invalid motion budget')
        axis=hint(delta)
        if axis is None:
            return self.reject('invalid_or_still')
        if self.terminal:
            return self.reject('boundary')
        if self.heading and direction(self.heading,axis)<COS:
            return self.reject('turn')
        if not self.states or not self.remember:
            states,why=register(self.local,self.point,self.consensus)
            if self.first is None:
                self.first=why
            if not states:
                return self.reject(why)
        else:
            states=self.states
        moves=[]
        for state in states:
            choices,why=options(self.local,state,delta,axis,self.heading,budget)
            if not choices:
                return self.reject(why)
            moves.extend(choices)
        first=moves[0]
        if not all(same_path(first,m) for m in moves[1:]):
            return self.reject('disagree')
        states=tuple(sorted({m.state for m in moves}))
        if len(states)>1 and not self.consensus:
            return self.reject('ambiguous')
        if any(m.cost>budget+TOL for m in moves):
            raise ValueError('Travel exceeded budget')
        self.terminal=any(x.u==x.v and x.u in self.local.stops for x in states)
        self.states=states
        self.point=(*first.via[-1][:2],self.point[2])
        self.heading=first.heading
        return first
