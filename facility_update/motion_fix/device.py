"""Post hoc control. Only vary GNSS noise handling, holding radio and stairs fixed."""
from .development import (net,read,src,sha256,pins,p,sm,receive,recover,gps,
    model,packet,verify_prefix,combine,score,stats,changes,defaultdict,np,HERE)

profiles=['off','reported_20','learned_20']

def compare():
    config,tree,slope=net()
    published=read('dev')['group']
    original=read('dev_seal')
    src.check(original['profile']==profiles[-1] and pins(original['source'])==original['source'],'Freeze')
    geometry,maps=p.geometry()
    src.check(maps==p.read(p.HERE/'locked.json')['public_maps'],'Map')
    hashes=pins(['dev.json','device.py','dev_seal.json','fusion.py','train.py','validate.py'])
    rows=[];digest=sha256()
    for site,f in src.files(src.EVAL):
        w=src.view(site,f)
        t=w['t']
        g=gps(f)
        raw=model.predict(w,*config)
        chart=sm.load_map(site,w['start'])
        obs=receive(sm.observations(f,chart[2]),t)
        stairs=p.registered(geometry[site],chart[1],False)
        corrected,_=recover(t,w['p'],w['start'],raw,obs,stairs)
        pack=packet(tree,g,t,w['start'],raw)
        short,m=verify_prefix(tree,g,t,w['start'],raw,pack)
        valid=np.isfinite(w['p'])&(w['p']>0)
        estimates={}
        for k in profiles:
            def run(n,msg):
                return combine(t[:n],corrected[:n],w['start'],chart[0],slope,
                               msg,k,obs[:n],stairs,valid[:n+1])
            full,used,alerts=run(len(t),pack)
            prefix,_,partial=run(m,short)
            np.testing.assert_array_equal(full[:m],prefix)
            np.testing.assert_array_equal(alerts[:m],partial)
            estimates[k]=full,used['gnss']
            digest.update(full.tobytes())
        rows.append((site,f,t,estimates))
    src.check(pins(hashes)==hashes,'Changed input')
    src.save_json(HERE/'device_seal.json',dict(source=hashes,prediction=digest.hexdigest(),
          prefixes=len(rows)*len(profiles),profiles=profiles))
    groups=defaultdict(list)
    for site,f,t,paths in rows:
        y=src.label(f)
        item={k:(score(t,x,y),n) for k,(x,n) in paths.items()}
        for s in (site,'all'):groups[s].append(item)
    result={}
    for site,batch in groups.items():
        table={k:[row[k][0] for row in batch] for k in profiles}
        scores={k:stats(v) for k,v in table.items()}
        for key,ref in [('off','facility'),('learned_20','facility_fix')]:
            src.check(scores[key]==published[site]['scores'][ref],'Reproduction')
        result[site]=dict(scores=scores,gnss={k:sum(v[k][1] for v in batch) for k in profiles},
                           reported_to_learned=changes(table['reported_20'],table['learned_20']))
        print(site,[(k,v['hit3'],v['hit5']) for k,v in scores.items()],result[site]['reported_to_learned'])
    src.save_json(HERE/'device.json',dict(development=True,posthoc=True,field_verified=False,
                  source=pins(['device_seal.json']),group=result))

if __name__=='__main__':compare()
