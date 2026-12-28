"""End-to-end development replay of the two causal updates on identical observations."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
from .radio import recover,HOME
from .lifespan import trace
from .ipin import predict as p
from .ipin.score import paired
from unseen_site.metrics import score,stats
from unseen_site import static_map as sm

def run():
    names=['radio.py','lifespan.py','joint.py','joint.md','ipin/locked.json','calibration.json','radio.json','lifespan.json']
    pins=lambda:{k:p.sha(HOME/k) for k in names}
    source=pins()
    for filename in ['radio.json','lifespan.json']:
        q=p.read(HOME/filename)['source']
        p.check(all(p.sha(HOME/k)==v for k,v in q.items()),'Input changed')
    prior=p.read(HOME/'calibration.json')['prior']
    spread=np.hypot(prior['angle_rad'],prior['speed_log'])
    locked=p.read(p.HERE/'locked.json')
    meta,maps=p.geometry()
    p.check(p.pins()==locked['source'] and locked['public_maps']==maps,'Map changed')
    index=p.read(p.src.HERE/'sealed.json')['hashes']
    before,after,combined=sha256(),sha256(),sha256()
    data=[]
    for site,f in p.src.files(p.src.EVAL):
        w=p.src.view(site,f)
        t=w['t']
        file=p.src.CACHE/('sealed-'+site+'-'+f.name)
        p.check(index[file.name]==p.sha(file),'Source changed')
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(t,z['t'])
            raw=z['learned'];base=z['learned_static']
        d=sm.load_map(site,w['start'])
        observations=sm.observe(sm.observations(f,d[2]),t)
        anchors=p.registered(meta[site],d[1],False)
        fixed,n=recover(t,w['p'],w['start'],raw,observations,anchors)
        no_update=sm.locate(w,fixed,d,observations) if n else base
        after.update(no_update.tobytes())
        result,mask=p.locate(w,fixed,d,observations,anchors)
        new=trace(no_update,result,mask,spread)['fade']
        if not n:
            np.testing.assert_array_equal(raw,fixed)
        # Full replay prefix. Starting point and geometry are known beforehand.
        m=len(t)//2
        w0={k:(v if k=='start' or v.ndim==0 else v[:m+int(k=='p')]) for k,v in w.items()}
        raw0,_=recover(t[:m],w0['p'],w0['start'],raw[:m],observations[:m],anchors)
        nom=sm.locate(w0,raw0,d,observations[:m])
        pred,event=p.locate(w0,raw0,d,observations[:m],anchors)
        prefix=trace(nom,pred,event,spread)['fade']
        np.testing.assert_array_equal(prefix,new[:m])
        for h,v in ((before,base),(combined,new)):h.update(v.tobytes())
        data.append((site,f,t,base,new,bool(np.isfinite(w['p']).any())))
    p.check(len(data)==9 and after.hexdigest()==p.read(HOME/'radio.json')['prediction'],'Replay mismatch')
    doc=dict(source=source,development=True,independent=False,field_verified=False,
           prefix=True,base=before.hexdigest(),prediction=combined.hexdigest(),scores={})
    bins=defaultdict(lambda:[[],[]])
    for site,f,t,base,new,baro in data:
        marks=p.src.label(f)
        measures=[score(t,v,marks) for v in [base,new]]
        for key in ['all',site,site+('_pressure' if baro else '_absent')]:
            for k,m in enumerate(measures):bins[key][k].append(m)
    for key,(a,b) in bins.items():
        x,y=[np.vstack(q)[:,1]>0 for q in (a,b)]
        doc['scores'][key]=dict(base=stats(a),joint=stats(b),paired=paired(b,a),
                       gained_floor=int((~x&y).sum()),lost_floor=int((x&~y).sum()))
    p.check(doc['scores']['all']['base']==p.read(p.src.HERE/'report.json')['scores']['learned_static']['all'],'Baseline')
    p.check(pins()==source,'Inputs changed')
    dest=HOME/'joint.json'
    if dest.exists():p.check(p.read(dest)==doc,'Different results')
    else:p.src.save_json(dest,doc)
    print(doc['scores']['all'])
if __name__=='__main__':run()
