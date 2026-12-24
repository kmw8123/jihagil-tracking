"""Paired IPIN 2017 development scoring. Only the displayed floor may change."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from route_transfer import site17 as site
from walk_graph import predict
from paired.score import tables,evaluate
from .pressure import require,correct,switches,fit,select

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'
ORIGINAL = HERE.parent/'walk_graph/results-external.json'


def source():
    files = ('PLAN.md pressure.py study.py ../route_transfer/site17.py ../walk_graph/predict.py '
             '../walk_graph/results-external.json ../walk_graph/stream-external.json '
             '../heldout_sources/ipin2017.py ../tracking/motion.py ../tracking/evaluate.py '
             '../paired/score.py ../tracking/source.py').split()
    return {f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files}


def channel(s,part,traces):
    for code in site.codes(s,part):
        require(part in ('train','validation'),'Development only')
        with np.load(site.release.SITE/part/(code+'.npz'),allow_pickle=False) as f:
            if part=='train':
                traces[s].append((f['POSI'],f['PRES']))
            else:
                yield code,f['PRES']


def latency(t,f,y,hits):
    counter = Counter(first=0,hit=0,by5=0,by10=0,censored=0,not_seen=0)
    for i in np.flatnonzero(np.diff(y[:,3])!=0):
        counter.update(first=1)
        if hits[i]:
            counter.update(hit=1)
            continue
        a = y[i+1,0]
        end = y[i+2,0] if i+2<len(y) else np.inf
        ok = (t>a)&(t<end)&(t<=a+10.)&(f==y[i+1,3])
        if ok.any():
            counter.update(by10=1,by5=int(t[ok][0]<=a+5.))
        elif end<=a+10. or t[-1]<a+10.:
            counter.update(censored=1)
        else:
            counter.update(not_seen=1)
    return counter


def compare(a,b):
    np.testing.assert_array_equal(a[:,[0,2]],b[:,[0,2]])
    out = dict(n=len(a),missing=int((~np.isfinite(a[:,0])).sum()))
    for name,radius in [('floor',np.inf),('joint3',3.),('joint5',5.)]:
        x,z = [(v[:,1]==1)&(v[:,0]<=radius) for v in (a,b)]
        out[name] = dict(old=int(x.sum()),new=int(z.sum()),gain=int((~x&z).sum()),loss=int((x&~z).sum()))
    return out


def score(models,choice):
    index = predict.ready('external')
    manifest = site.ready()
    old,new = [],[]
    flags = defaultdict(list)
    details = defaultdict(Counter)
    coverage = Counter()
    for s in site.SITES:
        model = models[s]
        for i,(code,p) in enumerate(channel(s,'validation',None)):
            w = site.load(s,code,manifest)
            g = predict.load('external',s,i,index)
            t,a = g['t'],g['graph']
            np.testing.assert_array_equal(t,w['t'])
            b = correct(t,a,p,w['start'][3],model,choice)
            m = len(t)//2
            short = correct(t[:m],a[:m],p[p[:,0]<=t[m-1]],w['start'][3],model,choice)
            np.testing.assert_array_equal(short,b[:m])
            np.testing.assert_array_equal(a[:,:2],b[:,:2])
            np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
            if not len(p) or len(model[0])==1:
                np.testing.assert_array_equal(a,b)
            coverage.update(walks=1,pressure=int(bool(len(p))),ticks=len(t),
                            changed=int((np.isfinite(a[:,2])&(a[:,2]!=b[:,2])).sum()))
            # Evaluation references are opened only after both streams are frozen.
            with np.load(site.release.SITE/'validation'/(code+'.npz'),allow_pickle=False) as f:
                y = f['POSI']
            np.testing.assert_array_equal(w['start'],y[0])
            for key,q,bank in [('old',a,old),('new',b,new)]:
                e = evaluate(t,q,y,g['origin'])
                bank.append(e)
                details[key].update(switches(q[:,2]))
                details[key].update(latency(t,q[:,2],y,e[:,1]))
            change = np.diff(y[:,3])!=0
            for name,yes in [('all',True),('pressure',bool(len(p))),('absent',not len(p)),
                             ('eligible',len(model[0])>1 and len(p)>0),*((k,k==s) for k in site.SITES)]:
                flags[name].append(np.full(len(change),yes,bool))
            flags['change'].append(change)
            flags['same'].append(~change)
            flags['pressure_change'].append(change & bool(len(p)))
            flags['pressure_same'].append(~change & bool(len(p)))
    a,b = np.vstack(old),np.vstack(new)
    require(tables(a)==json.loads(ORIGINAL.read_text('utf8'))['values']['graph']['scores'],
            'Baseline mismatch')
    result = {k:compare(a[m],b[m]) for k,rows in flags.items() for m in [np.concatenate(rows)]}
    return dict(coverage=coverage,groups=result,transitions=details)


def verify(doc):
    train = doc['training']
    require(source()==doc['source'] and select(train['folds'])==train['choice']
            and sum(row['train'] for row in train['sites'].values())==25,'Source or choice')
    groups = doc['groups']
    all_rows = groups['all']
    require(doc['coverage']['walks']==9 and doc['coverage']['ticks']==14739 and
            all_rows['n']==607 and all_rows['missing']==2 and groups['change']['n']==39 and
            [all_rows[k]['old'] for k in ('floor','joint3','joint5')]==[535,240,357],'Reference changed')
    for name,g in groups.items():
        for k in ('floor','joint3','joint5'):
            v = g[k]
            require(v['old']+v['gain']==v['new']+v['loss'] and 0<=v['loss']<=v['old']
                    and 0<=v['gain']<=g['n']-g['missing']-v['old'],'Pair arithmetic')
            if name in ('absent','CAR'):
                require(v['gain']==v['loss']==0,'Fallback changed')
    for k in ('floor','joint3','joint5'):
        for names in [site.SITES,('pressure','absent'),('change','same')]:
            for v,count in all_rows[k].items():
                require(sum(groups[s][k][v] for s in names)==count,'Partition mismatch')
    for k,v in doc['transitions'].items():
        require(v['first']==39==v['hit']+v['by10']+v['censored']+v['not_seen'] and
                v['hit']==groups['change']['floor'][k] and v['by5']<=v['by10'],'Delay totals')


def main():
    stamp = source()
    train = defaultdict(list)
    for s in site.SITES:
        list(channel(s,'train',train))
    models,meta = fit(train)
    doc = dict(source=stamp,training=meta,**score(models,meta['choice']))
    verify(doc)
    if OUTPUT.exists():
        require(doc==json.loads(OUTPUT.read_text('utf8')),'Changed aggregate')
    else:
        with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')
    print(meta,doc['coverage'],doc['groups']['all'])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
