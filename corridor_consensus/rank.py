"""Train candidate-relative risk with out-of-fold pace on FF_p1. No test input."""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from graph_walker import data, pace, beam, display, follow, freeze
from graph_walker.dev import previous
from pace_transfer import model as mixed
from map_filter.evaluate import require

WIDTH = 28


@dataclass
class Option:
    moving: bool
    valid: bool
    base: tuple
    rivals: list
    features: np.ndarray


def options(paths, tracker, pose, yaw, speed):
    net = paths.net
    last = tracker.previous
    best = tracker.take(yaw, speed*.25)
    e,u,s,b,c = tracker.hyp
    p = net.start[e]+net.unit[e]*u[:,None]
    chosen = np.linalg.norm(p-best,axis=1).argmin()
    current = paths.position(*pose)
    if np.linalg.norm(best-current)>1.:
        chosen = follow.alternative(paths,pose,chosen,e,u,c,'agree')
    base = (e[chosen],u[chosen])
    rivals = np.flatnonzero(np.linalg.norm(p[:16]-p[chosen],axis=1)>=.5)
    if not len(rivals):
        return Option(True,True,base,[],np.empty((0,WIDTH)))
    ix = np.r_[chosen,rivals]
    xy = p[ix]
    loc = [(e[i],u[i]) for i in ix]
    gap = np.array([min(20.,paths.move(pose,k,0.)[1]) for k in loc])
    weight = np.exp(-c/1.25)
    weight /= weight.sum()
    pair = np.linalg.norm(xy[:,None,:]-p[None,:,:],axis=-1)
    delta = xy-current
    theta = np.array([np.cos(yaw),np.sin(yaw)])
    projection = delta@theta
    sideways = np.abs(delta@np.array([-theta[1],theta[0]]))
    local = np.column_stack([np.minimum(20.,c[ix]), np.abs(s[ix]-1.), b[ix],
              np.abs(pace.wrap(net.heading[e[ix]]-yaw-b[ix])), gap,
              np.clip(projection,-20,20), np.minimum(sideways,20),
              (pair<1.)@weight, (pair<=3.)@weight, (pair<=5.)@weight,
              np.minimum(15.,pair)@weight])
    turn = 0. if last is None else abs(pace.wrap(yaw-last))
    displacement = xy[1:]-xy[0]
    common = np.column_stack([np.full(len(rivals),speed),np.full(len(rivals),turn),
              np.full(len(rivals),1./(weight@weight)), np.linalg.norm(displacement,axis=1),
              displacement@theta, np.abs(pace.wrap(net.heading[e[rivals]]-net.heading[e[chosen]]))])
    values = np.column_stack([np.broadcast_to(local[0],local[1:].shape),local[1:],common])
    require(values.shape==(len(rivals),WIDTH) and np.isfinite(values).all(),'Rank features')
    return Option(True,True,base,loc[1:],values)


def walk(paths, values, v):
    # Features are generated on the unmodified reference display.
    t,_,heading,valid,origin = values
    pose = paths.nearest(origin)
    target = pose
    tracker = beam.Beam(paths.net,origin)
    for i in range(len(t)):
        if not valid[i] or v[i]<=0:
            yield Option(False,bool(valid[i]),target,[],np.empty((0,WIDTH)))
            continue
        choice = options(paths,tracker,pose,heading[i],v[i])
        target = choice.base
        pose,_ = paths.move(pose,target,.75)
        yield choice


def loss(d):
    return np.minimum(d,10.)/10.+(d>3.)+2.*(d>5.)


def samples(paths,frames,t,y):
    ix = previous(t,y.time)
    for i in np.flatnonzero(y.use):
        j = ix[i]
        if j<0 or y.time[i]-t[j]>=.25+1.e-9 or not frames[j].rivals:
            continue
        q = frames[j]
        loc = np.array([paths.position(*k) for k in [q.base,*q.rivals]])
        costs = loss(np.linalg.norm(loc-y.points[i],axis=1))
        yield q.features,costs[0]-costs[1:]


def train():
    source = [(i,pace.prepare(obs),y) for i,obs,y in data.load_development()]
    ground = list(mixed.graph_rows())
    optical = list(mixed.optical_rows())
    require(len(ground)==len(source)==42 and len(optical)==73,'Training scope')
    paths = display.Paths(beam.development())
    examples = []
    info = Counter()
    folds = []
    for fold in range(5):
        included = [row for row, item in zip(ground,source,strict=True) if item[0]!=fold]
        speed = mixed.fit((mixed.stack(included),mixed.stack(optical)))
        folds.append(dict(train=len(included),omitted=42-len(included),pace=freeze.digest(speed)))
        for held,v,y in source:
            if held!=fold:
                continue
            frames = list(walk(paths,v,pace.speed(v,speed)))
            grouped = list(samples(paths,frames,v[0],y))
            info.update(walks=1,marks=int(y.use.sum()),usableWalks=int(bool(grouped)),usable=len(grouped))
            for x,z in grouped:
                examples.append((x,z,np.full(len(z),1./len(grouped)/len(z))))
    x,y,w = (np.concatenate(r) for r in zip(*examples))
    require(info['walks']==42 and np.isclose(w.sum(),info['usableWalks']),'Walk weights')
    info.update(pairs=len(y),positive=int(sum(y>0)),negative=int(sum(y<0)),neutral=int(sum(y==0)))
    ranker = ExtraTreesRegressor(n_estimators=128,max_depth=9,min_samples_leaf=12,max_features=.7,
                                  random_state=20261226,n_jobs=1).fit(x,y,sample_weight=w)
    pace_model = mixed.fit((mixed.stack(ground),mixed.stack(optical)))
    return ranker,pace_model,dict(counts=info,folds=folds,pace=freeze.digest(pace_model),
                                  trees=freeze.digest(ranker),features=WIDTH)


def predict(frames,ranker):
    rows = np.concatenate([q.features for q in frames])
    pred = ranker.predict(rows) if len(rows) else np.empty(0)
    at = 0
    for q in frames:
        n = len(q.rivals)
        if n:
            i = int(pred[at:at+n].argmax())
            yield q.rivals[i],float(pred[at+i])
        else:
            yield None,0.
        at += n
    require(at==len(pred),'Prediction alignment')


def screen(paths,origin,frames,ranked,policy):
    require(policy in ('base','stable','positive'),'Unknown selection rule')
    pose = paths.nearest(origin)
    last = None
    stats = Counter(fast=0,missingFrames=0,edits=0,alternatives=0,strong=0,disconnected=0)
    out = np.full((len(frames),2),np.nan)
    target = out.copy()
    active = np.zeros(len(frames),dtype=bool)
    for i,(q,(alternative,margin)) in enumerate(zip(frames,ranked,strict=True)):
        if not q.valid:
            stats.update(missingFrames=1)
            last = None
            continue
        picked = q.base
        if q.moving:
            strong = alternative is not None and margin>=.25
            if alternative is not None:
                stats['alternatives']+=1
            if strong:
                stats['strong']+=1
            if ((policy=='positive' and alternative is not None and margin>0.)
                or (policy=='stable' and strong and last is not None and
                    paths.move(last,alternative,0.)[1]<=1.)):
                picked = alternative
                active[i] = True
                stats['edits']+=1
            last = alternative if strong else None
            original = paths.position(*pose)
            pose,gap = paths.move(pose,picked,.75)
            if not np.isfinite(gap):
                stats.update(disconnected=1,missingFrames=1)
                continue
            if np.linalg.norm(paths.position(*pose)-original)>.750001:
                stats['fast']+=1
        else:
            last = None
            if i and np.isfinite(target[i-1]).all():
                target[i] = target[i-1]
        if not np.isfinite(target[i]).all():
            target[i] = paths.position(*picked)
        out[i] = paths.position(*pose)
    return out,target,active,stats
