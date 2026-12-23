"""Read-only graph instrumentation. A match identifies a registration, not a room."""
from collections import Counter, defaultdict
from itertools import combinations
from math import asin, degrees, dist, hypot
from station_passages.graph import PassageMap

EPS = 1e-7
WALK = {'ordinary','approach'}


class Tagged(PassageMap):
    def __init__(self,lines):
        self.labels=defaultdict(set)
        self.incident=defaultdict(set)
        self.parents=defaultdict(set)
        super().__init__(lines)
        self.native={i:(k[2][0],k[2][2]) for k,i in self._nodes.items()
                     if isinstance(k,tuple) and len(k)==3 and k[0]=='vertex'}

    def _arc(self,u,v,length,line):
        super()._arc(u,v,length,line)
        kind=line.kind
        if kind=='walk':
            mouth=any(isinstance(n,tuple) and n[0]=='mouth' for n in (line.a,line.b))
            kind='approach' if mouth else 'ordinary'
        self.labels[min(u,v),max(u,v)].add(kind)
        for n in (u,v):
            self.incident[n].add(kind)
        self.parents[v].add(u)
        if line.both:
            self.parents[u].add(v)

    def xyz(self,i):
        return self._positions[i][0]

    def kinds(self,edge):
        a,b=edge
        return self.incident[a] if a==b else self.labels[edge]

    def point(self,edge,t):
        a,b=map(self.xyz,edge)
        return tuple(x+(y-x)*t for x,y in zip(a,b))


def unit(a,b):
    x,y=b[0]-a[0],b[1]-a[1]
    return x/hypot(x,y),y/hypot(x,y)


def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]


def angular(lines):
    if len(lines)<2:
        return 'no_pair'
    u=[unit(a,b) for a,b in lines]
    s=max(abs(a[0]*b[1]-a[1]*b[0]) for a,b in combinations(u,2))
    angle=degrees(asin(min(s,1.)))
    for bound in (1e-6,.001,.1,1.,5.,30.,90.):
        if angle<=bound:
            return 'up_to_'+str(bound)


def original(graph,loc):
    if len(loc)<2 or any(a==b for a,b in loc):
        return 'no_pair'
    if any(i not in graph.native for edge in loc for i in edge):
        return 'incomplete'
    lines=[(graph.native[a],graph.native[b]) for a,b in loc]
    a,b=max(lines,key=lambda x:dist(*x))
    u=unit(a,b)
    d=max(abs((p[0]-a[0])*u[1]-(p[1]-a[1])*u[0]) for pair in lines for p in pair)
    return 'collinear' if d<=EPS else 'noncollinear'


def describe(graph,loc):
    kinds=set()
    z=[]
    lines=[]
    nodes=0
    for edge,(t,_) in loc.items():
        kinds.update(graph.kinds(edge))
        z.append(graph.point(edge,t)[2])
        if edge[0]==edge[1]:
            nodes+=1
        else:
            lines.append(tuple(sorted(map(graph.xyz,edge))))
    if len(loc)<2:
        shape='unique' if loc else 'missing'
    elif nodes:
        shape='nodes_and_edges' if lines else 'nodes'
    else:
        a,b=lines[0]
        u=unit(a,b)
        def off(p):
            return abs((p[0]-a[0])*u[1]-(p[1]-a[1])*u[0])
        if all(dist(a[:2],x[:2])<=EPS and dist(b[:2],y[:2])<=EPS for x,y in lines):
            shape='same_extent'
        elif all(max(off(x),off(y))<=EPS for x,y in lines):
            shape='collinear'
        else:
            shape='noncollinear'
    extent = max(z)-min(z) if z else 0.
    height='same' if extent<=EPS else 'within_5cm' if extent<=.05 else 'over_5cm'
    source='+'.join(sorted(kinds)) or 'none'
    return dict(shape=shape,height=height,source=source,matches=str(len(loc)),
                native=original(graph,loc),angle=angular(lines),
                repeat=any(dist(a,c)<=EPS and dist(b,d)<=EPS
                           for (a,b),(c,d) in combinations(lines,2)),
                nonwalk=bool(kinds-WALK),node=bool(nodes))


def travelled(a,b,prev,last):
    # Both ends of the last directed segment must lie on this 3D arc, in order.
    length=dist(a,b)
    def fraction(x):
        return sum((r-p)*(q-p) for p,q,r in zip(a,b,x))/length**2
    lo,hi=fraction(prev),fraction(last)
    if not (-EPS/length<=lo<hi<=1+EPS/length):
        return False
    return all(dist(tuple(p+t*(q-p) for p,q in zip(a,b)),x)<=EPS
               for t,x in ((lo,prev),(hi,last)))


def ingress(graph,loc,via):
    if via is None:
        return 'no_prior'
    prev,last=via[-2:]
    found=0
    for edge,(t,_) in loc.items():
        if dist(graph.point(edge,t),last)>EPS:
            continue
        a,b=edge
        arcs=[(i,b) for i in graph.parents[b]] if a==b else [(a,b),(b,a)]
        if any(u in graph.parents[v] and travelled(graph.xyz(u),graph.xyz(v),prev,last)
               for u,v in arcs):
            found+=1
    return 'unique' if found==1 else 'multiple' if found else 'missing'


def consensus(graph,loc,move,prior,budget,tolerance=EPS):
    """Conservative sufficiency for this step only. Reject even a single endpoint."""
    if not loc or any(a==b or graph.kinds((a,b))-WALK for a,b in loc):
        return None
    h=unit((0,0),move)
    ends=[]
    spans=Counter()
    for (a,b),(t,_) in loc.items():
        point=graph.point((a,b),t)
        u,v=a,b
        if dot(unit(graph.xyz(u),graph.xyz(v)),h)<0:
            u,v=b,a
        if u not in graph.parents[v]:
            return None
        d=unit(graph.xyz(u),graph.xyz(v))
        if dot(d,h)<.5-1e-10 or (prior and dot(d,prior)<.5-1e-10):
            return None
        dest=graph.xyz(v)
        cost=dist(point,dest)
        ratio=min(budget/cost,dot(move,d)/dist(point[:2],dest[:2]))
        if (1-ratio)*cost<=EPS or cost*ratio<.05:
            return None
        q=tuple(x+ratio*(y-x) for x,y in zip(point,dest))
        if dist(q[:2],point[:2])<.05:
            return None
        ends.append(q)
        spans[tuple(sorted(map(graph.xyz,(a,b))))]+=1
    if any(dist(q,ends[0])>tolerance for q in ends):
        return None
    return ends[0],spans


def diagnosis(full,walk,start,move,prior,budget,via):
    a,b=(g._locations(start,EPS) for g in (full,walk))
    if len(a)<2 and len(b)<2:
        raise ValueError('Ambiguity not reproduced')
    first,second=describe(full,a),describe(walk,b)
    pattern=('both' if len(a)>1 and len(b)>1 else
             'full_only' if len(a)>1 else 'walk_only')
    old=ingress(walk,b,via)
    x=consensus(full,a,move,prior,budget)
    y=consensus(walk,b,move,prior,budget)
    same=bool(x and y and dist(x[0],y[0])<=EPS and first['height']=='same'
              and first['shape'] in ('same_extent','collinear'))
    cover=same and x[1]==y[1]
    x2=consensus(full,a,move,prior,budget,.001)
    y2=consensus(walk,b,move,prior,budget,.001)
    nearby=bool(x2 and y2 and dist(x2[0],y2[0])<=.001 and x2[1]==y2[1]
                and first['height']=='same' and first['native']=='collinear')
    return dict(full=first,walk=second,overlap=pattern,ingress=old,
                native_1mm=nearby,
                walk_agrees=bool(y),all_agree=same,all_proven=cover)
