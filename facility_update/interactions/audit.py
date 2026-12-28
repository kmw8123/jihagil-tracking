"""Post hoc pairing by past events at or before each display tick."""
from pathlib import Path
from ..motion_fix.development import (net,read,src,sha256,p,sm,receive,recover,gps,
    model,packet,combine,score,stats,np)
HERE=Path(__file__).parent

def partition(t,events):
    recent=np.full(len(t),'none',dtype='U10')
    stairs=recent.copy()
    when=-np.inf
    step=-np.inf
    typ='none'
    for i,stamp in enumerate(t):
        if events[i,1]:
            when=stamp
            typ='radio'
        if events[i,2]:
            when=step=stamp
            typ='stairs'
        if np.isfinite(when):
            recent[i]=typ if stamp-when<=10 else 'older'
        if np.isfinite(step):
            dt=stamp-step
            stairs[i]='first' if dt<=10 else 'middle' if dt<=30 else 'late'
    return recent,stairs

def compare(pairs):
    a,b=[np.vstack(blocks) for blocks in zip(*pairs,strict=True)]
    out=dict(markers=len(a),walks=len(pairs))
    for radius in [3,5]:
        left,right=[(r[:,0]<=radius)&(r[:,1]==1) for r in (a,b)]
        out['m'+str(radius)]=dict(before=int(sum(left)),after=int(sum(right)),
            gain=int(sum(right&~left)),lost=int(sum(left&~right)))
    return out

def group(rows):
    keys=sorted({key for _,_,tag in rows for key in tag})
    table={'all':compare([(a,b) for a,b,_ in rows])}
    for k in keys:
        pairs=[(a[tag==k],b[tag==k]) for a,b,tag in rows if (tag==k).any()]
        table[str(k)]=compare(pairs)
    return table

def run():
    config,tree,slope=net()
    geometry,maps=p.geometry()
    src.check(maps==p.read(p.HERE/'locked.json')['public_maps'],'Maps')
    names=['PLAN.md','audit.py','../motion_fix/dev.json','../motion_fix/fusion.py',
           '../motion_fix/train.py','../motion_fix/validate.py','../radio.py','../branches/radio_guard.py']
    pins=lambda:{k:p.sha(HERE/k) for k in names}
    source=pins()
    frozen=read('dev')['group']['all']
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
        paths={}
        for mode in ['facility','facility_fix','radio_fix']:
            out,_,ev=combine(t,x,w['start'],chart[0],slope,msg,'off' if mode=='facility' else 'learned_20',
                            obs,anchors if mode!='radio_fix' else None,ok)
            paths[mode]=(out,partition(t,ev))
            digest.update(out.tobytes());digest.update(ev.tobytes())
        batch.append((f,t,paths))
    src.check(pins()==source,'Changed code')
    src.save_json(HERE/'seal.json',dict(source=source,prediction=digest.hexdigest()))
    results=[]
    for f,t,paths in batch:
        y=src.label(f)
        at=t.searchsorted(y[1:,0],side='right')-1
        src.check((at>=0).all(),'Before start')
        marks={k:score(t,v[0],y) for k,v in paths.items()}
        results.append((marks,paths['facility'][1][0][at],paths['facility_fix'][1][1][at]))
    for k in marks:
        src.check(stats([r[k] for r,_,_ in results])==frozen['scores'][k],'Control')
    tables={}
    for index,(k,prior) in enumerate([('gnss','facility'),('stairs','radio_fix')],1):
        tab=group([(r[0][prior],r[0]['facility_fix'],r[index]) for r in results])
        orig=frozen['compared'][prior+'_to_facility_fix']
        src.check((orig['gained'],orig['lost'])==(tab['all']['m5']['gain'],tab['all']['m5']['lost']),'Comparison')
        tables[k]=tab
        print(k,tab,flush=True)
    src.save_json(HERE/'summary.json',dict(tables=tables,source=p.sha(HERE/'seal.json'),
                     development=True,posthoc=True,field_verified=False))

if __name__=='__main__':run()
