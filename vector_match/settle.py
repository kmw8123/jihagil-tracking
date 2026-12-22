"""Limit displacement from a moving target while filtering jitter."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import sys
from field16 import prepare, assessment
from map_motion import compute, inputs, policy as old, motion, surface, MODES
from route_transfer.online import dot, cap
from . import arc, sensors, learn, carry, evaluate, online, policy, HERE, stamps
from .sensors import sv

NAMES=('tight','medium','loose','gated')
LIMIT=dict(tight=.25,medium=.55,loose=1.,gated=.55)


def version(group):
    return evaluate.source(group) | stamps('settle.py online.py carry.py stronger-development.json '
          'motion-development.json motion-regression.json'+
          (' bounded-development.json' if group=='regression' else ''))


class Adjust:
    def __init__(self,name):
        self.last=None
        self.guarded=name=='gated'
        self.limit=LIMIT[name]
        self.speed=0j

    def tick(self,base,target,step):
        a=complex(*base[:2])
        goal=complex(*target[:2])
        if self.last is None:
            self.last=a
        predicted=self.last+step
        residual=predicted-goal
        # Allow some lag to reduce very short changes. Always follow a
        # sustained shift, even if the inertial course has been biased.
        length=self.limit
        if self.guarded and abs(goal-a)<.01:
            length*=.25
        filtered=goal+cap(.70*residual,length)
        move=filtered-self.last
        if abs(self.speed)>.25 and dot(self.speed,move)<-.50*abs(self.speed)*abs(move):
            if abs(step)<.15 or dot(move,step)<.5*abs(move)*abs(step):
                move=cap(move,.24)
        self.speed=cap(move,1.5)
        self.last+=self.speed
        return self.last.real,self.last.imag,base[2]


class Session:
    """Run the magnetic search once per tick, sharing only across radio masks."""
    def __init__(self,bank,angle,stride,net,modes):
        self.raw=online.Tracker(bank,angle,stride,net,'rotate')
        self.follow={k:carry.Follow(False) for k in modes}
        self.adjust={k:{name:Adjust(name) for name in NAMES} for k in modes}

    def tick(self,level,heading,velocity,turn,rise,vertical,h,observations):
        z0=self.raw
        u=z0.relative.tick(heading,heading,turn,0.)[0]
        advance=.5*sum(z0.walk.tick(heading,velocity,turn,rise))
        pairs=z0.search.tick(level,vertical,h,u)
        z=np.array([p for p,_ in pairs],complex)
        features=np.array([x for _,x in pairs],dtype='f').reshape(len(pairs),18)
        q=online.rank.rate(z0.net,features)
        anchor,w=z0.state.tick(level,advance,z,q)
        out={}
        if observations.keys()!=self.follow.keys():
            raise ValueError('Missing frame')
        for k,(base,age) in observations.items():
            if level!=base[2]:
                raise ValueError('Floor mismatch')
            target=self.follow[k].tick(base,age,anchor,w)
            out[k]=dict(prior=base,direct=target,**{
                        name:filter_.tick(base,target,advance)
                        for name,filter_ in self.adjust[k].items()})
        return out


def worker(args):
    group,i=args
    a=inputs.load(i)
    coef=np.array(old.read('preference')['coefficients'])
    data=prepare.load(i)
    angle=surface.surface(a).angle
    bank=arc.index(sv.split(i[0] if i in sv.ALL else None)[0],data['origin'])
    state=Session(bank,angle,motion.coefficients(i),learn.load(i),MODES)
    h=sensors.load(i)
    series={m:evaluate.prior(a,group,i,m,coef)[:2] for m in MODES}
    outputs={m:{k:[] for k in ('prior','direct',*NAMES)} for m in MODES}
    times=[]
    for j in range(len(h)):
        obs={k:(base[j],age[j]) for k,(base,age) in series.items()}
        start=perf_counter_ns()
        out=state.tick(a['floor'][j],a['heading'][j],a['velocity'][j],a['turn'][j],
                       a['rise'][j],data['field'][j,0],h[j],obs)
        times.append((perf_counter_ns()-start)*1.e-6)
        for m,v in out.items():
            for k,y in v.items():
                outputs[m][k].append(y)
    return {m:({k:np.array(v) for k,v in views.items()},series[m][1])
            for m,views in outputs.items()},times


def choose(modes):
    options={}
    for name in ('prior',*NAMES):
        value=[0,0,0]
        for m in policy.PRIMARY:
            r=modes[m]
            a,b=r['scores']['prior'],r['scores'][name]
            rev=r['screens'][name]['reverse_4']
            if (b['pass5']<a['pass5'] or b['p90_m']>a['p90_m']*1.10+1. or
                    rev>r['screens']['prior']['reverse_4']):
                break
            value=[value[0]+b['pass5'],value[1]+b['pass3'],value[2]-rev]
        else:
            options[name]=value
    return dict(options=options,selected=max(options,key=options.get))


def main(group):
    src=version(group)
    if group=='regression':
        dev=policy.read('bounded-development')
        if dev['source']!=version('development') or dev['choice']!=choose(dev['modes']):
            raise ValueError('Model changed')
    ids=compute.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=dict(zip(ids,pool.map(worker,[(group,i) for i in ids]),strict=True))
    labels=assessment.labels(group)
    control=policy.read('stronger-'+group)['modes']
    tables={}
    for m in MODES:
        rows=[(label,*runs[i][0][m]) for i,label in labels.items()]
        tables[m]=r=assessment.table(rows)
        for k in ('scores','screens','paired'):
            for name in (('direct',) if k=='paired' else ('prior','direct')):
                if r[k][name]!=control[m][k][name]:
                    raise ValueError('Live and batch scoring differ')
        print(m,[(k,s['pass5'],s['pass3'],r['screens'][k]['reverse_4'])
                 for k,s in r['scores'].items()],flush=True)
    choice=choose(tables) if group=='development' else dev['choice']
    print(choice,flush=True)
    if src!=version(group):
        raise ValueError('Changed inputs')
    times=np.concatenate([row[1] for row in runs.values()])
    sv.train.dump(HERE/('bounded-'+group+'.json'),dict(source=src,choice=choice,modes=tables,
                  ticks=len(times),p95_ms=round(float(np.percentile(times,95)),4)))


if __name__=='__main__':
    main(sys.argv[1])
