"""Post-hoc limits for connected displays. Never pass a target to a tracker."""
from collections import Counter
import heapq
from pathlib import Path
import numpy as np
from graph_walker import follow
from .run import HERE, mf, read, save, stamp, require, previous
from .rank_eval import inputs

HORIZONS = (1, 4, 8, 20)


class Reach:
    def __init__(self, paths, center, radius):
        require(np.isfinite(center).all() and np.isfinite(radius) and radius>0, 'Invalid disk')
        net = paths.net
        d = center-net.start
        u = np.sum(net.unit*d,axis=1)
        side = np.sum((d-u[:,None]*net.unit)**2,axis=1)
        span = np.sqrt(np.maximum(radius**2-side,0.))
        self.lo = np.maximum(u-span,0.)
        self.hi = np.minimum(u+span,net.length)
        self.within = (side<=radius**2+1.e-9)&(self.lo<=self.hi+1.e-9)
        self.paths = paths
        self.dist = {}
        heap = []
        def improve(i,cost):
            if cost<self.dist.get(i,np.inf):
                self.dist[i] = cost
                heapq.heappush(heap,(cost,i))
        for e in np.flatnonzero(self.within):
            improve(paths.start[e],self.lo[e])
            improve(paths.end[e],net.length[e]-self.hi[e])
        while heap:
            cost,v = heapq.heappop(heap)
            if cost > self.dist[v]:
                continue
            for e in paths.out[v]:
                improve(paths.end[e],cost+net.length[e])

    def minimum(self, pose):
        e,u = pose
        p = self.paths
        n = p.net.length[e]
        require(0<=e<len(p.start) and -1.e-6<=u<=n+1.e-6, 'Bad pose')
        direct = max(0.,self.lo[e]-u,u-self.hi[e]) if self.within[e] else np.inf
        return min(direct, u+self.dist.get(p.start[e],np.inf),
                   n-u+self.dist.get(p.end[e],np.inf))


def history(paths,values,speed):
    t,_,yaw,valid,origin = values
    agent = mf.beam.Beam(paths.net,origin)
    pose = paths.nearest(origin)
    past = [pose]
    moving = np.zeros(len(t),bool)
    bank = []
    chosen = pose
    targets = []
    display = np.full((len(t),2),np.nan)
    for j in range(len(t)):
        step = []
        if valid[j] and speed[j]>0:
            moving[j] = True
            raw = agent.take(yaw[j],speed[j]*.25)
            e,u,_,_,cost = agent.hyp
            pos = paths.net.start[e]+paths.net.unit[e]*u[:,None]
            goal = np.linalg.norm(pos-raw,axis=1).argmin()
            picked = goal
            if np.linalg.norm(paths.position(*pose)-raw)>1.:
                picked = follow.alternative(paths,pose,goal,e,u,cost,'agree')
            step = list(zip(e,u,strict=True))
            chosen = step[picked]
            pose,gap = paths.move(pose,chosen,.75)
            require(np.isfinite(gap),'No connected baseline')
        past.append(pose)
        targets.append(paths.position(*chosen))
        bank.append(step)
        if valid[j]:
            display[j] = paths.position(*pose)
    return display,past,moving,bank,np.array(targets)


def diagnose(paths,values,y,history,summary):
    t = values[0]
    shown,past,moving,banks,goals = history
    idx = previous(t,y.time)
    for i in np.flatnonzero(y.use):
        j = idx[i]
        for limit,counts in summary.items():
            if j<0 or y.time[i]-t[j]>.250000001 or not np.isfinite(shown[j]).all():
                counts['missing']+=1
                continue
            if np.linalg.norm(shown[j]-y.points[i])<=limit:
                counts['hit']+=1
                continue
            current = np.linalg.norm(goals[j]-y.points[i])<=limit
            disk = Reach(paths,y.points[i],limit)
            immediate = False
            candidate = False
            for q in banks[j]:
                candidate |= bool(np.linalg.norm(paths.position(*q)-y.points[i])<=limit)
                alt,gap = paths.move(past[j],q,.75)
                if np.isfinite(gap) and np.linalg.norm(paths.position(*alt)-y.points[i])<=limit:
                    immediate = True
            possible = []
            for window in HORIZONS:
                a = max(0,j+1-window)
                minimum = disk.minimum(past[a])
                budget = .75*int(sum(moving[a:j+1]))
                possible.append(minimum<=budget+1.e-7)
                counts['reached'+str(window)] += int(possible[-1])
            require(possible == sorted(possible),'Non-monotone reach')
            require(not immediate or possible[0],'Alternative outside disk')
            key = 'first'+str(HORIZONS[possible.index(True)]) if any(possible) else 'over5s'
            counts[key]+=1
            counts.update(misses=1,goodGoal=int(current),goodCandidate=int(candidate),
                          oneStepCandidate=int(immediate),needsEarlierDespiteGoodGoal=int(current and not possible[0]),
                          needsEarlierDespiteGoodCandidate=int(candidate and not possible[0]))


def run():
    files = dict(inputs(),**{k:stamp(HERE/k) for k in ('reach.py','REACH.md','rank.json','report.json')})
    model,digest = mf.train()
    save(HERE/'reach-lock.json',dict(files=files,pace=digest))
    print('Frozen retrospective question',flush=True)
    paths,_,walks = mf.validation()
    summary = {m:Counter(missing=0,first1=0,first4=0,first8=0,first20=0,over5s=0) for m in (3,5)}
    checks = Counter()
    for i,(obs,y) in enumerate(walks,1):
        values = mf.pace.prepare(obs)
        speed = mf.pace.speed(values,model)
        trace = history(paths,values,speed)
        arr = dict(trace=trace[0],sumESS=0,refreshes=0,fast=0,missingFrames=0)
        metrics = mf.assess(values[0],arr,y)[0]
        checks.update(metrics)
        diagnose(paths,values,y,trace,summary)
        if i%16==0:
            print(i,'walks',flush=True)
    baseline = read(HERE/'rank.json')
    for key in ('trips','marks','frames','hit3','hit5','ends','episodes','recovered','afterHit','endErrorCm'):
        require(checks[key]==baseline['arms']['base']['display'][key], 'Control '+key)
    for r,counts in summary.items():
        require(counts['hit']+counts['misses']+counts['missing']==1034,'Partition')
        require(counts['goodGoal']==baseline['audit']['base']['displayLoss'+str(r)],'Goal drift')
        print(r,dict(counts))
    save(HERE/'reach.json',dict(lock=stamp(HERE/'reach-lock.json'),postHoc=True,
            usesScoringLabels=True,deployable=False,fieldVerified=False,
            horizons={str(r):v for r,v in summary.items()}))


if __name__=='__main__':
    run()
