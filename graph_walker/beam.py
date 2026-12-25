"""Causal matching on directed, connected line segments. No waypoint order."""
from zipfile import ZipFile
import json
import numpy as np
from .fetch import ROOT,verify
from .data import SCALE
from .pace import wrap, DT


class Network:
    def __init__(self,doc,scale):
        p={n["id"]:np.array(n["position"],float)*scale for n in doc["nodes"]}
        edges=set()
        for e in doc['edges']:
            a,b=e['source'],e['target']
            if np.linalg.norm(p[b]-p[a])>1e-4:
                edges.update(((a,b),(b,a)))
        edges=sorted(edges)
        self.start=np.array([p[a] for a,b in edges])
        self.end=np.array([p[b] for a,b in edges])
        self.length=np.linalg.norm(self.end-self.start,axis=1)
        self.unit=(self.end-self.start)/self.length[:,None]
        self.heading=np.arctan2(self.unit[:,1],self.unit[:,0])
        by={}
        for i,(a,b) in enumerate(edges):
            by.setdefault(a,[]).append(i)
        self.next=np.full((len(edges),max(map(len,by.values()))),-1,dtype=int)
        for i,(a,b) in enumerate(edges):
            indices=by[b]
            self.next[i,:len(indices)]=indices


def development():
    verify(ROOT/"Floor Plans.zip")
    with ZipFile(ROOT/"Floor Plans.zip") as z:
        return Network(json.loads(z.read("Floor Plans/FF_p1.json")),SCALE[1])


class Beam:
    def __init__(self,net,origin,width=96):
        self.net=net
        self.width=width
        self.last=origin.copy()
        self.hyp=None
        self.count=0
        self.previous=None
        self.switches=0

    def initial(self,theta):
        net=self.net
        along=np.clip(((self.last-net.start)*net.unit).sum(axis=1),0,net.length)
        error=np.linalg.norm(net.start+net.unit*along[:,None]-self.last,axis=1)
        a=wrap(net.heading-theta)
        cost=(error/1.15)**2 + np.minimum(abs(a),1.7)**2*1.5
        nearest=np.argsort(cost,kind="stable")[:10]
        e=np.repeat(nearest,9)
        scale=np.tile(np.arange(8,17)/12.,len(nearest))
        return e,along[e],scale,np.zeros(len(e)),cost[e]+.55*((scale-1)/.19)**2

    def take(self,theta,metres):
        net=self.net
        if self.hyp is None:
            self.hyp=self.initial(theta)
        e,u,s,y,c=self.hyp
        old=net.start[e]+net.unit[e]*u[:,None]
        amount=s*metres
        u=u+amount
        c=c*.997
        # Follow every branch reached in this tick. Distance left after a node
        # is carried to the next edge. Only the state score is shared.
        for _ in range(12):
            crossing=u>=net.length[e]
            if not crossing.any():
                break
            stable=np.flatnonzero(~crossing)
            moved=np.flatnonzero(crossing)
            src,k=np.nonzero(net.next[e[moved]]>=0)
            src=moved[src]
            into=net.next[e[src],k]
            turn=abs(wrap(net.heading[e[src]]-net.heading[into]))
            idx=np.r_[stable,src]
            u=np.r_[u[stable],u[src]-net.length[e[src]]]
            e=np.r_[e[stable],into]
            c=c[idx];s=s[idx];y=y[idx];old=old[idx]
            c[len(stable):]+=.11*turn**2
        if (u>net.length[e]+1e-7).any():
            raise ValueError("nonphysical graph hop")
        point=net.start[e]+net.unit[e]*u[:,None]
        direction=np.arctan2(point[:,1]-old[:,1],point[:,0]-old[:,0])
        err=wrap(direction-theta-y)
        spin=abs(wrap(theta-self.previous)) if self.previous is not None else 0.
        c+=metres*(np.minimum((err/.55)**2,5.5)*(.58 if spin>.20 else 1.0)+.09*((s-1)/.22)**2)
        # Learn yaw offset slowly from straight, connected motion, without
        # using the route chosen by the test subject.
        y=np.clip(y+np.where((abs(err)<.62)&(spin<.18),.09*err,0),-.55,.55)
        idx=np.argsort(c,kind="stable")
        # Distinct positions and pace hypotheses can survive the same junction.
        code=e*100000+np.rint(u*3).astype(int)*100+np.rint(12*s).astype(int)
        picks=np.unique(code[idx],return_index=True)[1]
        idx=idx[np.sort(picks)[:self.width]]
        c=c[idx]-c[idx[0]]
        self.hyp=(e[idx],u[idx],s[idx],y[idx],c)
        self.previous=theta
        self.count+=1
        point=point[idx]
        # A position posterior is not a command to teleport a displayed walker.
        # Take an actual hypothesis nearest the high-probability cluster.
        mass=np.exp(-c/1.25)
        centre=np.average(point,axis=0,weights=mass)
        gap=np.linalg.norm(point-self.last,axis=1)
        pref=np.minimum(np.linalg.norm(point-centre,axis=1),4.)+.32*c+.15*np.minimum(gap,4.)
        winner=pref.argmin()
        self.switches+=int(gap[winner]>1.5)
        self.last=point[winner]
        return self.last.copy()


def follow(net,values,v):
    t,x,h,ok,origin=values
    tracker=Beam(net,origin)
    out=np.full((len(t),2),np.nan)
    for i in range(len(t)):
        if ok[i]:
            out[i]=tracker.take(h[i],DT*v[i]) if v[i]>0 else tracker.last
    return (t,out),tracker.switches
