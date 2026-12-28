"""Freeze parameters and algorithm before prediction, score only on a separate command."""
import sys,hashlib,json
from collections import defaultdict
import numpy as np
from . import fit, model, static_map as sm
from .source import TRAIN,VAL,EVAL,HERE,files,view,path,build,label,save_json,CACHE,check
from .metrics import stats,score
from scipy.spatial import cKDTree

ARMS=('constant','learned','learned_plan','constant_static','learned_static')
def read(f):return json.loads(f.read_text('utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def signature():
    return fit.code()|{n:sha(HERE/n) for n in ('protocol.md','fit.json','weights.json','run.py','static_map.py')}
def key(site,f):return CACHE/('sealed-'+site+'-'+f.name)
def predict():
    lock=read(HERE/'fit.json')
    check(fit.code()==lock['inputs'] and TRAIN==lock['train'] and VAL==lock['val'],'Source change')
    weights=read(HERE/'weights.json')
    net={k:np.array(q['data'],dtype=q['dtype']) for k,q in weights.items()}
    check(fit.digest(net)==lock['model_hash'],'Weights')
    sig=signature()
    save_json(HERE/'freeze_v3.json',sig)
    prior=read(HERE/'freeze_v2.json')
    check(all(prior[k]==sig[k] for k in sig if k!='run.py'),'Resume only with unchanged predictor')
    build(EVAL)
    counts=defaultdict(int);audit={}
    for site,f in files(EVAL):
        w=view(site,f);d=sm.load_map(site,w['start'])
        events=sm.observations(f,d[2])
        obs=sm.observe(events,w['t'])
        counts[site]+=sum(o is not None for o in obs)
        def infer(x,q):
            ref=model.predict(x,None,.25)
            p=model.predict(x,net,lock['alpha'])
            return dict(constant=ref,learned=p,learned_plan=sm.locate(x,p,d,[None]*len(q)),
                       constant_static=sm.locate(x,ref,d,q),learned_static=sm.locate(x,p,d,q))
        target=key(site,f)
        if target.exists():
            with np.load(target,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['t'],w['t'])
                tracks={k:z[k] for k in ARMS}
        else:
            tracks=infer(w,obs)
        half=len(w['t'])//2
        # Prefix test with a masked tail. Matching GEMM shapes avoids different float32
        # BLAS kernels for the last row of truncated arrays. No future samples survive.
        part={k:v.copy() for k,v in w.items()}
        for k,v in part.items():
            if v.ndim and k!='start':v[half+int(k=='p'):]=0
        early=sm.observe([e for e in events if e[0]<=w['t'][half-1]],w['t'][:half])
        prefix=infer(part,early+[None]*(len(obs)-half))
        for k in ARMS:np.testing.assert_array_equal(tracks[k][:half],prefix[k][:half])
        if not target.exists():
            with target.open('xb') as g:np.savez(g,t=w['t'],**tracks)
        with np.load(target,allow_pickle=False) as z:
            for k in ARMS:np.testing.assert_array_equal(z[k],tracks[k])
        audit[target.name]=sha(target)
        print('sealed',site,len(audit),flush=True)
    check(signature()==sig and len(audit)==sum(EVAL.values()),'Incomplete replay')
    save_json(HERE/'sealed.json',dict(ticks_with_static_signals=dict(counts),hashes=audit))

def verify_sites():
    groups=[];digests=[]
    for batch in (TRAIN,VAL,EVAL):
        geo=[];seen=set()
        for site,f in files(batch):
            geo.extend(np.radians(label(f)[:,1:3]))
            with np.load(f) as z:seen.add(hashlib.sha256(z['ACCE'].tobytes()).digest())
        lat,lon=np.array(geo).T
        groups.append(6371000*np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        digests.append(seen)
    dist={}
    for i,j,k in [(0,1,'train_validation'),(0,2,'train_target'),(1,2,'validation_target')]:
        dist[k]=round(float(cKDTree(groups[i]).query(groups[j])[0].min())/1000,2)
        check(not digests[i]&digests[j] and dist[k]>1,'Site overlap or repeated input')
    return dist

def grade():
    check(signature()==read(HERE/'freeze_v3.json'),'Changed model')
    index=read(HERE/'sealed.json')['hashes']
    check(len(index)==sum(EVAL.values()),'Missing forecasts')
    report={'min_distance_km':verify_sites(),'scores':{}}
    rows=defaultdict(lambda:defaultdict(list));paired=defaultdict(list)
    for s,f in files(EVAL):
        k=key(s,f)
        check(sha(k)==index[k.name],'Changed forecast')
        y=label(f)
        with np.load(k,allow_pickle=False) as z:
            for arm in ARMS:
                a=score(z['t'],z[arm],y)
                rows[arm][s].append(a);rows[arm]['all'].append(a)
                paired[arm].append((a[:,0]<=5)&(a[:,1]==1))
    for arm in ARMS:
        m={s:stats(v) for s,v in rows[arm].items()}
        base='constant_static' if arm.endswith('_static') else 'constant'
        a=np.concatenate(paired[arm]); b=np.concatenate(paired[base])
        m['paired']=dict(baseline=base,gain=int((a&~b).sum()),loss=int((b&~a).sum()),
                         walks_up=sum(int(x.sum()>y.sum()) for x,y in zip(paired[arm],paired[base])),
                         walks_down=sum(int(x.sum()<y.sum()) for x,y in zip(paired[arm],paired[base])))
        m['macro_pct5']=round(sum(100*m[s]['hit5']/m[s]['points'] for s in EVAL)/len(EVAL),3)
        m['all_sites_95']=all(m[s]['hit5']>=.95*m[s]['points'] for s in EVAL)
        check(m['all']['points']==607,'Wrong benchmark scope')
        print(arm,m['all']['hit5'],m['all']['hit3'],m['all']['floor'],[m[s]['pct5'] for s in EVAL])
        report['scores'][arm]=m
    save_json(HERE/'report.json',report)

if __name__=='__main__':
    {'predict':predict,'grade':grade}[sys.argv[1]]()
