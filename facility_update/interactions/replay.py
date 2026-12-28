"""Post hoc comparison only. Neither policy is selected on these scores."""
from .audit import (HERE,net,read,src,sha256,p,sm,receive,recover,gps,
    model,packet,combine,score,stats,np,partition,group)
from .dual import display,widths
from ..motion_fix.development import changes,defaultdict

def run():
    config,tree,slope=net()
    geometry,maps=p.geometry()
    src.check(maps==p.read(p.HERE/'locked.json')['public_maps'],'Maps')
    names=['REPLAY.md','replay.py','dual.py','summary.json','audit.py','../motion_fix/dev.json',
           '../motion_fix/fusion.py','../motion_fix/train.py','../motion_fix/validate.py','../radio.py',
           '../branches/radio_guard.py']
    pins=lambda:{k:p.sha(HERE/k) for k in names}
    source=pins()
    baseline=read('dev')['group']
    digest=sha256();batch=[]
    for site,f in src.files(src.EVAL):
        w=src.view(site,f)
        t=w['t']
        raw=model.predict(w,*config)
        msg=packet(tree,gps(f),t,w['start'],raw)
        chart=sm.load_map(site,w['start'])
        obs=receive(sm.observations(f,chart[2]),t)
        anchors=p.registered(geometry[site],chart[1],False)
        x,_=recover(t,w['p'],w['start'],raw,obs,anchors)
        ok=np.isfinite(w['p'])&(w['p']>0)
        def get(k):
            out,_,ev=combine(t,x,w['start'],chart[0],slope,msg,k,obs,anchors,ok)
            return out,ev
        free=get('off')
        full=get('learned_20')
        radius=widths(msg)
        more=display(x,free,full,slope,radius)
        for n in (len(t)//4,len(t)//2,3*len(t)//4):
            cut=lambda z:(z[0][:n],z[1][:n])
            old=display(x[:n],cut(free),cut(full),slope,{k:v for k,v in radius.items() if k<n})
            for k in more:np.testing.assert_array_equal(more[k][:n],old[k])
        outputs=dict(facility=free[0],facility_fix=full[0],**more)
        for path in outputs.values():
            np.testing.assert_array_equal(path[:,2],free[0][:,2])
            digest.update(path.tobytes())
        batch.append((site,f,t,outputs,partition(t,free[1])[0]))
    src.check(pins()==source,'Inputs')
    src.save_json(HERE/'replay_seal.json',dict(source=source,prediction=digest.hexdigest(),prefixes=len(batch)*6))
    groups=defaultdict(list)
    for site,f,t,outputs,tags in batch:
        y=src.label(f)
        idx=t.searchsorted(y[1:,0],side='right')-1
        src.check((idx>=0).all(),'Before start')
        item={k:score(t,path,y) for k,path in outputs.items()},tags[idx]
        for s in [site,'all']:groups[s].append(item)
    data={}
    for s,rows in groups.items():
        metrics={k:[v[k] for v,_ in rows] for k in outputs}
        scores={k:stats(v) for k,v in metrics.items()}
        for k in ['facility','facility_fix']:
            src.check(scores[k]==baseline[s]['scores'][k],'Control differs')
        versus={k:changes(metrics['facility_fix'],metrics[k]) for k in more}
        data[s]=dict(scores=scores,compared=versus)
        print(s,[(k,v['hit5'],v['hit3'],v['median_m'],v['transition5']) for k,v in scores.items()],versus)
    tags={k:group([(r['facility_fix'],r[k],tag) for r,tag in groups['all']]) for k in more}
    src.save_json(HERE/'replay.json',dict(source=p.sha(HERE/'replay_seal.json'),development=True,
                  posthoc=True,field_verified=False,group=data,by_event=tags))

if __name__=='__main__':run()
