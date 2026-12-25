"""Forward-only character motion on the same input graph, in metres."""
from heapq import heappush,heappop
from functools import lru_cache
import numpy as np
from .beam import Beam
from .pace import DT


class Paths:
    def __init__(self,net):
        # Use adjacency, not matched coordinates. Different storeys or sides
        # of a divider may project to the same point.
        self.net=net
        self.end=np.where(net.next<0,len(net.next),net.next).min(axis=1)
        self.start=np.full(len(self.end),-1,int)
        self.out={}
        for j,indices in zip(self.end,net.next):
            neighbours=indices[indices>=0]
            self.start[neighbours]=j
            self.out[int(j)]=neighbours
        if (self.start<0).any():
            raise ValueError("Missing reverse link")
        lookup={(int(a),int(b)):e for e,(a,b) in enumerate(zip(self.start,self.end))}
        self.reverse=np.array([lookup[(int(b),int(a))] for a,b in zip(self.start,self.end)])
        assert np.allclose(net.end[self.reverse],net.start)
        self.routes=lru_cache(maxsize=96)(self._routes)

    def _routes(self,goal):
        # Distance and first step from every connected node to the target.
        q=[(0.,goal)]
        dist={goal:0.}
        first={}
        while q:
            cost,v=heappop(q)
            if cost>dist[v]:
                continue
            for e in self.out[v]:
                u=int(self.end[e])
                new=float(cost+self.net.length[e])
                if new<dist.get(u,np.inf):
                    dist[u]=new
                    first[u]=self.reverse[e]
                    heappush(q,(new,u))
        return dist,first

    def position(self,e,u):
        return self.net.start[e]+self.net.unit[e]*u

    def nearest(self,origin):
        net=self.net
        u=np.clip(((origin-net.start)*net.unit).sum(axis=1),0,net.length)
        dist=np.linalg.norm(net.start+net.unit*u[:,None]-origin,axis=1)
        i=dist.argmin()
        return i,u[i]

    def move(self,pose,target,budget):
        if not (0<=budget<=.750001):
            raise ValueError("Invalid walking budget")
        i,u=pose
        j,v=target
        length=self.net.length
        if not (0<=u<=length[i]+1e-6 and 0<=v<=length[j]+1e-6):
            raise ValueError("Point outside an edge")
        if self.reverse[j]==i:
            j,v=i,length[j]-v
        if i==j:
            return (i,u+np.clip(v-u,-budget,budget)),abs(v-u)
        options=[]
        for g,last,tail in ((self.start[j],j,v),(self.end[j],self.reverse[j],length[j]-v)):
            dist,first=self.routes(int(g))
            for a,exit_e,z in ((self.start[i],self.reverse[i],u),(self.end[i],i,length[i]-u)):
                if a in dist:
                    options.append((float(z+dist[a]+tail),int(exit_e),z,a,g,last,tail,first))
        if not options:
            return pose,np.inf
        total,e,z,a,g,last,tail,first=min(options,key=lambda o:o[0])
        if budget<=z:
            return (e,length[e]-z+budget),total
        budget-=z
        while a!=g:
            e=first[a]
            if budget<=length[e]:
                return (e,budget),total
            budget-=length[e]
            a=self.end[e]
        return (last,min(tail,budget)),total


def display(paths,values,v,tracker=None):
    t,_,h,ok,origin=values
    net=paths.net
    tracker=Beam(net,origin) if tracker is None else tracker
    pose=paths.nearest(origin)
    initial=float(np.linalg.norm(paths.position(*pose)-origin))
    prev=paths.position(*pose)
    raw=np.full((len(t),2),np.nan)
    out=np.full_like(raw,np.nan)
    stats=dict(alignCm=round(initial*100),unlinked=0,moving=0,lagOver5=0,rawFast=0,shownFast=0)
    last=origin.copy()
    for k in range(len(t)):
        if not ok[k]:
            continue
        if v[k]>0:
            point=tracker.take(h[k],v[k]*DT)
            e,u=tracker.hyp[:2]
            loc=net.start[e]+net.unit[e]*u[:,None]
            d=np.linalg.norm(loc-point,axis=1)
            idx=d.argmin()
            if d[idx]>1.e-5:
                raise AssertionError("Posterior did not select a graph hypothesis")
            limit=min(.75,1.7*v[k]*DT+.06)
            pose,gap=paths.move(pose,(e[idx],u[idx]),limit)
            stats["moving"]+=1
            stats["rawFast"]+=int(np.linalg.norm(point-last)>.750001)
            last=point
            raw[k]=point
            if not np.isfinite(gap):
                stats["unlinked"]+=1
                continue
            stats["lagOver5"]+=int(gap>5.)
        else:
            raw[k]=last
            limit=0.
        out[k]=paths.position(*pose)
        step=np.linalg.norm(out[k]-prev)
        stats["shownFast"]+=int(step>.750001)
        assert step<=limit+1e-5
        prev=out[k]
    return (t,raw),(t,out),stats
