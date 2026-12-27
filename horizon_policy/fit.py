"""Generate only training labels by replaying one four-tick action at each marker."""
from collections import Counter
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from graph_walker import data,pace,display,beam,freeze
from graph_walker.dev import previous
from corridor_consensus.rank import loss
from corridor_consensus.rank_eval import inputs as prior
from map_filter.evaluate import require,save,stamp,read
from .pace import HERE,load
from .policy import records,H,WIDTH,rollout,compatible,move


def version():
    keys=('PLAN.md','fit.py','policy.py','pace.py','pace-lock.json','trial.py',
          '../corridor_consensus/rank-lock.json','../corridor_consensus/rank.json')
    return dict(parent=prior(),files={k:stamp(HERE/k) for k in keys})


def outcome(paths,frames,i,trial,yaw,speed,start):
    # Later samples only determine the training outcome after a plan was chosen.
    steps=rollout(paths,trial,yaw[i],speed[i])
    pose=start
    active=True
    for offset,target in enumerate(steps):
        j=i+offset
        q=frames[j]
        active=active and compatible(q,yaw[j],yaw[i])
        if q.valid and q.moving:
            pose=move(paths,pose,target if active else q.base)
    return paths.position(*pose)


def pairs(paths,record,t,yaw,speed,truth):
    frames,base,features=record
    ix=previous(t,truth.time)
    for k in np.flatnonzero(truth.use):
        j=int(ix[k])
        i=j-H+1
        if i<0 or truth.time[k]-t[j]>=.25+1.e-9:
            continue
        if not all(q.valid for q in frames[i:j+1]) or not frames[i].rivals:
            continue
        ends=np.stack([outcome(paths,frames,i,v,yaw,speed,base[i]) for v in frames[i].rivals])
        normal=np.linalg.norm(paths.position(*base[j+1])-truth.points[k])
        alternatives=np.linalg.norm(ends-truth.points[k],axis=1)
        yield features[i],loss(normal)-loss(alternatives),normal,alternatives


def train():
    files=version()
    paths=display.Paths(beam.development())
    models=[load(i) for i in range(5)]
    counts=Counter()
    examples=[]
    for fold,obs,y in data.load_development():
        values=pace.prepare(obs)
        speed=pace.speed(values,models[fold])
        record=records(paths,values,speed)
        rows=list(pairs(paths,record,values[0],values[2],speed,y))
        counts.update(walks=1,markers=int(y.use.sum()),usable=len(rows),usableWalks=int(bool(rows)))
        for x,delta,normal,alternatives in rows:
            examples.append((x,delta,np.full(len(delta),1./len(rows)/len(delta))))
            counts.update(base5=int(normal<=5),base3=int(normal<=3),
                           possibleGain5=int(normal>5 and min(alternatives)<=5),
                           possibleLoss5=int(normal<=5 and max(alternatives)>5),
                           possibleGain3=int(normal>3 and min(alternatives)<=3),
                           possibleLoss3=int(normal<=3 and max(alternatives)>3))
        if counts['walks']%10==0:
            print('Training walks',counts['walks'],flush=True)
    x,y,w=(np.concatenate(rows) for rows in zip(*examples))
    require(counts['walks']==42 and counts['markers']==921 and np.isclose(w.sum(),counts['usableWalks']),
            'Training coverage or weight')
    require(x.shape==(len(y),WIDTH) and np.isfinite(y).all(),'Training examples')
    model=ExtraTreesRegressor(n_estimators=128,max_depth=9,min_samples_leaf=12,
                  max_features=.7,random_state=20261227,n_jobs=1).fit(x,y,sample_weight=w)
    counts.update(pairs=len(y),positive=int(sum(y>1.e-9)),negative=int(sum(y< -1.e-9)),
                  neutral=int(sum(abs(y)<=1.e-9)))
    require(version()==files,'Files changed')
    lock=dict(version=files,training=counts,trees=freeze.digest(model),features=WIDTH)
    save(HERE/'lock.json',lock)
    print('Frozen before validation',counts,flush=True)
    return model
