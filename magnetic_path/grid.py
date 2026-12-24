"""Paired grid comparison on the same half-second clocks and floor states."""
import sys
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from moving_grid import evaluate as grid
from . import evaluate as ev,steady,field,model as m,check,save,read,stamp


def evaluate_choices(t,a,base,choice,track,cut,n):
    x={k:track[k][:n] for k in ('base','z','v','x')}
    prior=grid.d.screen(x,grid.d.deterministic(x['x']))
    fixed=tuple(z[:n] for z in choice)
    def follow(b):
        return steady.apply(t[:n],b,fixed,a['v'][:n],cut)[0]
    loc=follow(base[:n])
    return dict(previous=base[:n],support=prior,relative=loc,
                midpoint=.5*(loc+prior),grid_start=follow(prior))


def replay(mode,model,cut):
    files=grid.g.ready(mode,'validation')
    p=ev.fit.sv.rt.p
    src=p.ready()
    records=[]
    last_site=None
    for site,i,a,view,base,origin in ev.control.prior.inputs(mode):
        if last_site!=site:
            atlas=field.Atlas([field.routes(w) for w in p.train(site,src)])
            last_site=site
            print(mode,'grid',site,flush=True)
        track=grid.g.load('validation-'+mode,site,i,files)
        w=p.load((site,'validation',i),src)
        check(not {'mark','POSI','z'}&set(w),'Query contains labels')
        np.testing.assert_array_equal(track['t'],w['t'])
        for k in ('t','v'):
            np.testing.assert_array_equal(track[k],a[k])
        np.testing.assert_array_equal(track['base'][:,2],base[:,2])
        np.testing.assert_array_equal(track['base'][0],base[0])
        check(np.isfinite(base).all() and np.isfinite(track['base']).all(),'Clock coverage')
        def run(n):
            inp={k:a[k][:(n+1)//2] if k in ('z','score') else a[k][:n] for k in ('z','score','s','v','t')}
            data=m.inputs(atlas,inp,view[:n],base[:n],w['mag'][:n],w['valid'][:n])
            q=m.choose(data,lambda x:ev.trees.predict(model,x))
            paths=evaluate_choices(a['t'],a,base,q,track,cut,n)
            return paths,q
        screens,choice=run(len(base))
        half=len(base)//2
        early,c=run(half)
        for key,x in early.items():
            np.testing.assert_array_equal(x,screens[key][:half])
        for x,y in zip(choice,c,strict=True):
            np.testing.assert_array_equal(x[:half],y)
        records.append((site,i,a['t'],origin,screens,choice))
    check(len(records)==63 and src==p.ready() and files==grid.g.ready(mode,'validation'),'Inputs changed')
    return records


def audit(records):
    grade=ev.control.ev
    samples=defaultdict(list)
    tags=[]
    routes={}
    for site,i,t,origin,screens,_ in records:
        y=grade.truth(site,i)
        way=grade.points(y)
        tags.extend([routes.setdefault((site,min(way,way[::-1])),len(routes))]*(len(y)-1))
        samples['multi'].append(np.full(len(y)-1,np.any(np.diff(y[:,3])!=0)))
        for k,screen in screens.items():
            samples[k].append(grade.evaluate(t,screen,y,origin))
    multi=np.concatenate(samples.pop('multi'))
    z={k:np.vstack(v) for k,v in samples.items()}
    result={}
    for name,mask in [('all',np.ones_like(multi)),('multi',multi),('single',~multi)]:
        group=np.unique(np.array(tags)[mask],return_inverse=True)[1]
        values={k:v[mask] for k,v in z.items()}
        left=values['support']
        diffs={k:grade.paired(left,val,group) for k,val in values.items() if k!='support'}
        cross={}
        for radius in (3,5):
            x=(left[:,0]<=radius)&(left[:,1]==1)
            right=values['relative']
            b=(right[:,0]<=radius)&(right[:,1]==1)
            cross[str(radius)]={'both':int((x&b).sum()),'support_only':int((x&~b).sum()),
                'relative_only':int((~x&b).sum()),'neither':int((~x&~b).sum())}
        result[name]=dict(cross=cross,vs_support=diffs)
    return result

def main(mode):
    check(mode in ('research','phone'),'Only paired grid sites')
    src=ev.version(mode,mode)
    old=read('steady-'+mode)
    check(all(old['source'][k]==v for k,v in src.items()),'Changed inputs')
    src.update(stamp('grid.py GRID.md steady.py steady-'+mode+'.json ../moving_grid/decision.py '
                     '../moving_grid/generate.py ../moving_grid/evaluate.py ../moving_grid/results-'+mode+'.json '
                     '../moving_grid/validation-'+mode+'.json'))
    doc=read('weights-'+mode)
    records=replay(mode,doc['model'],doc['threshold'])
    stats=ev.control.grade(mode,records,doc['threshold'])
    for key,g in stats['groups'].items():
        g['scores'].pop('instant')
        g['delta'].pop('instant')
        check(g['scores']['relative']==old['groups'][key]['scores']['relative'],'Changed relative')
    control=grid.read('results-'+mode)
    check(stats['groups']['all']['scores']['support']==control['values']['support']['scores']
          and all(control['stats']['support'][k]==v for k,v in stats['motion']['support'].items()),
          'Different grid control')
    joint=audit(records)
    check(src==stamp(' '.join(src)),'Changed files')
    save('grid-'+mode,dict(source=src,mode=mode,threshold=doc['threshold'],checks=len(records),
                           joint=joint,**stats))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
