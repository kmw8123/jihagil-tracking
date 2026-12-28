"""Frozen development replay. No reference coordinates enter the predictors."""
from hashlib import sha256
from collections import defaultdict
import numpy as np
from .learn import setup,load,read,sha,HERE,src,adjust
from ..ipin import predict as p
from ..ipin.score import paired
from ..lifespan import trace
from ..radio import recover
from unseen_site import static_map as sm
from unseen_site.metrics import stats,score

def run():
    names=['PLAN.md','learn.py','run.py','fit.json','../joint.json','../ipin/locked.json','../ipin/update.py']
    pins=lambda:{name:sha(HERE/name) for name in names}
    source=pins()
    prior=read(HERE.parent/'calibration.json')['prior']
    spread=np.hypot(prior['angle_rad'],prior['speed_log'])
    locked=read(p.HERE/'locked.json')
    meta,maps=p.geometry()
    src.check(locked['public_maps']==maps and locked['source']==p.pins(),'Unpinned geometry')
    joint=read(HERE.parent/'joint.json')
    src.check(all(sha(HERE.parent/name)==v for name,v in joint['source'].items()),'Reference changed')
    index=read(src.HERE/'sealed.json')['hashes']
    net=setup()
    coef=load()
    hashes={key:sha256() for key in ('selected','residual','pdr','pdr_residual')}
    data=[]
    for site,f in src.files(src.EVAL):
        w=src.view(site,f)
        t=w['t']
        file=src.CACHE/('sealed-'+site+'-'+f.name)
        src.check(index[file.name]==sha(file),'Reference model changed')
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(t,z['t'])
            raw=z['learned'];base=z['learned_static']
        d=sm.load_map(site,w['start'])
        obs=sm.observe(sm.observations(f,d[2]),t)
        anchors=p.registered(meta[site],d[1],False)
        def forward(frame,c,known=None):
            x,view=adjust(frame,net,c)
            n=len(x)
            fitted,count=recover(t[:n],view['p'],view['start'],x,obs[:n],anchors)
            if c is None:
                np.testing.assert_array_equal(x,raw[:n])
            no_update=known if known is not None and not count else sm.locate(view,fitted,d,obs[:n])
            updated,events=p.locate(view,fitted,d,obs[:n],anchors)
            result=trace(no_update,updated,events,spread)['fade']
            return x,result
        ref,a=forward(w,None,base)
        cand,b=forward(w,coef)
        m=len(t)//2
        early={k:(v if k=='start' or v.ndim==0 else v[:m+int(k=='p')]) for k,v in w.items()}
        short,head=forward(early,coef)
        np.testing.assert_array_equal(short,cand[:m])
        np.testing.assert_array_equal(head,b[:m])
        np.testing.assert_array_equal(b[:,2],a[:,2])
        paths=dict(selected=a,residual=b,pdr=ref,pdr_residual=cand)
        for k,v in paths.items():hashes[k].update(v.tobytes())
        data.append((site,f,t,paths))
    checksums={k:h.hexdigest() for k,h in hashes.items()}
    src.check(len(data)==9 and checksums['selected']==joint['prediction'],'Sealed outputs changed')
    src.check(source==pins(),'Source changed')
    seal=dict(predictions=checksums,source=source,prefix=True)
    src.save_json(HERE/'sealed.json',seal)
    groups=defaultdict(lambda:defaultdict(list))
    for site,f,t,paths in data:
        y=src.label(f)
        for name,x in paths.items():
            e=score(t,x,y)
            for k in (site,'all'):groups[k][name].append(e)
    results={}
    for k,v in groups.items():
        results[k]={name:stats(rows) for name,rows in v.items()}
        results[k]['change']=paired(v['residual'],v['selected'])
        src.check(results[k]['selected']==joint['scores'][k]['joint'],'Incorrect comparison')
    src.save_json(HERE/'scores.json',dict(locked=sha(HERE/'sealed.json'),development=True,
                  field_verified=False,chosen_on_validation=read(HERE/'fit.json')['preferred'],scores=results))
    print(results['all'])
if __name__=='__main__':run()
