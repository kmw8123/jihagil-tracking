"""Remove accidental backtracking from the correction, while following actual turns."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap,dot
from . import follow as f,evaluate as e,display,train,cache,read,save,check,source,MODES,SITES

PAIRS={'base_filter':'prior','learned_filter':'learned','combined_filter':'combined'}


class Steady:
    def __init__(self):
        self.level=self.screen=None
        self.last=self.earlier=self.velocity=0j

    def tick(self,point,level,v):
        if not np.isfinite([point,level,v]).all():
            raise ValueError('Invalid fix')
        if self.screen is None:
            self.screen=point
            self.level=level
            return point
        delta=point-self.screen
        if level!=self.level:
            self.last=self.earlier=self.velocity=0j
            move=cap(delta,1.5)
        else:
            v=cap(v,1.5)
            # Carry forward only the residual velocity, never smooth through a turn in the IMU.
            true_turn=(abs(v)>.14 and abs(self.velocity)>.14 and
                       dot(v,self.velocity)<.30*abs(v)*abs(self.velocity))
            direction=.67*self.last+.33*self.earlier
            residual=cap(direction-self.velocity,.70)
            move=v+.42*(delta-v)+.23*residual
            if true_turn:
                move=v+.30*cap(delta-v,1.)
            elif abs(v)>.12:
                axis=v/abs(v)
                move-=.80*min(0.,dot(move,axis))*axis
            if (not true_turn and dot(move,direction)<0 and
                    (abs(v)<.12 or dot(move,v)<.50*abs(move)*abs(v))):
                move=.24*move+.36*direction+.34*v
            move=cap(move,1.5)
            self.earlier,self.last=self.last,move
            self.velocity=v
        self.screen+=move
        self.level=level
        return self.screen


def emit(screen,v):
    check(len(screen)==len(v),'Missing step')
    state=Steady()
    out=screen.copy()
    for i,(x,y,level) in enumerate(screen):
        p=state.tick(complex(x,y),level,v[i])
        out[i,:2]=p.real,p.imag
    return out


def analyze(mode):
    check(mode in MODES,'Unknown mode')
    src=f.provenance(mode)|source('STEADY.md steady.py follow-'+mode+'.json')
    ref=read('results-'+mode)['values']|read('follow-'+mode)['values']
    files=cache.ready(mode)
    models=train.load(mode)
    rows=defaultdict(list)
    metrics=defaultdict(Counter)
    errors=defaultdict(list)
    routes=[]
    ids={}
    walks=0
    for site in SITES:
        for i in range(e.c.infer.rec.N[site]):
            a=cache.load(site,i,mode,files)
            inputs={k:a[k] for k in ('base','v','t','z','q')}
            views,rank,pool=display.rerank(inputs,models)
            views.update(f.emit(inputs,views,rank,pool)[0])
            n=len(pool)//2
            for k,old in PAIRS.items():
                views[k]=emit(views[old],a['v'])
                np.testing.assert_array_equal(views[k][:n],emit(views[old][:n],a['v'][:n]))
            for name in (*PAIRS,*PAIRS.values()):
                screen=views[name]
                metrics[name].update(e.ev.motion(a['base'],screen))
                step=np.diff(screen[:,0]+1j*screen[:,1])
                errors[name].append(abs(step-a['v'][1:]))
            y=e.ev.truth(site,i)
            for k in metrics:
                rows[k].append(e.ev.evaluate(a['t'],views[k],y,a['origin']))
            order=e.ev.points(y)
            routes.extend([ids.setdefault((site,min(order,order[::-1])),len(ids))]*(len(y)-1))
            walks+=1
        print(mode,site,walks,flush=True)
    data={k:np.vstack(x) for k,x in rows.items()}
    multi=np.concatenate([np.full(len(piece),piece[:,2].any()) for piece in rows['prior']])
    report={}
    for k,v in data.items():
        s=e.ev.tables(v)
        old=PAIRS.get(k,k)
        if old==k:
            check(s==ref[k]['scores'],'Upstream scores changed')
        d=np.concatenate(errors[k])
        report[k]=dict(scores=s,motion=metrics[k],median_step_disagreement_m=round(float(np.median(d)),4),
                       p90_step_disagreement_m=round(float(np.percentile(d,90)),4),
                       multi=int(e.ev.success(v)[multi].sum()),single=int(e.ev.success(v)[~multi].sum()),
                       paired=e.ev.paired(data['prior'],v,np.array(routes)),
                       versus=e.ev.paired(data[old],v,np.array(routes)))
        print(mode,k,s['pass5'],s['pass3'],metrics[k]['reverse'],metrics[k]['reverse_2s'],flush=True)
    check(len(ids)==25 and walks==63 and len(routes)==691 and multi.sum()==475 and
          files==cache.ready(mode) and src==f.provenance(mode)|source('STEADY.md steady.py follow-'+mode+'.json'),
          'Coverage or input change')
    save('steady-'+mode,dict(mode=mode,source=src,checks=walks,routes=len(ids),values=report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        analyze(sys.argv[1])
