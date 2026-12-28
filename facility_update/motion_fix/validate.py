"""Screen GNSS estimates on construction-independent CNR validation only."""
import json
from hashlib import sha256
import numpy as np
from .train import HERE,src,sha,pins,gps,model,setup,train,match
from .fusion import packet,combine
from unseen_site.metrics import score,stats

PROFILES=['off']+[k+'_'+str(n) for n in [10,20,35] for k in ['learned','reported']]
def read(name):return json.loads((HERE/(name+'.json')).read_text('utf8'))
def net():
    previous=read('fit')
    src.check(pins(previous['source'])==previous['source'],'Fit source')
    config=setup()
    tree,d=train(config)
    src.check(all(d[k]==previous[k] for k in d),'Fit differs')
    return config,tree,d['slope']
def verify_prefix(tree,g,t,start,raw,pack):
    m=len(t)//2
    small=packet(tree,g[g[:,0]<=t[m-1]],t[:m],start,raw[:m])
    n=len(small[1])
    for x,y in zip([*small[0],small[1]],[*pack[0],pack[1]],strict=True):
        np.testing.assert_array_equal(x,y[:n])
    return small,m

def quality(rows):
    out=[]
    for t,y,pack in rows:
        obs,est=pack
        use,err,w=match(obs,t,y)
        out.extend(zip(w,err,obs[3][use],est[use]))
    if not out:return dict(matches=0,marks=0)
    w,e,r,d=np.array(out).T
    err=lambda x:round(float(np.average(abs(x-e),weights=w)),4)
    return dict(matches=len(e),marks=int(round(w.sum())),mae_reported=err(r),mae_learned=err(d))

def selection(table):
    def rank(k):
        z=table[k]
        return z['hit5'],z['hit3'],-z['median_m'],-z['used']
    return max([k for k in table if not k.startswith('reported')],key=rank)

def validate():
    config,tree,slope=net()
    sources=pins(['fit.json','fusion.py','validate.py','../branches/validation.json',
                  '../../unseen_site/metrics.py'])
    sequences=[];sig=sha256()
    for s,f in src.files(src.VAL):
        src.check(s=='2019','Validation site')
        w=src.view(s,f)
        t=w['t']
        g=gps(f)
        raw=model.predict(w,*config)
        pack=packet(tree,g,t,w['start'],raw)
        small,m=verify_prefix(tree,g,t,w['start'],raw,pack)
        output={}
        for k in PROFILES:
            x,u,e=combine(t,raw,w['start'],(0,1,2),slope,pack,k)
            short,_,mask=combine(t[:m],raw[:m],w['start'],(0,1,2),slope,small,k)
            np.testing.assert_array_equal(x[:m],short)
            np.testing.assert_array_equal(e[:m],mask)
            output[k]=(x,u)
            sig.update(x.tobytes())
        sequences.append((t,f,pack,raw,output))
    manifest=dict(validation=src.VAL,source=sources,prediction=sig.hexdigest(),prefixes=len(sequences)*len(PROFILES))
    src.save_json(HERE/'validation_seal.json',manifest)
    measured=[(t,src.label(f),pack,raw,out) for t,f,pack,raw,out in sequences]
    basic=stats([score(t,raw,y) for t,y,_,raw,_ in measured])
    src.check(basic==read('../branches/validation')['no_plan'],'No-plan control')
    table={}
    for k in PROFILES:
        rows=[score(t,out[k][0],y) for t,y,_,_,out in measured]
        table[k]=dict(**stats(rows),used=sum(out[k][1]['gnss'] for *_,out in measured))
    result=dict(selected=selection(table),validation=True,field_verified=False,raw=basic,table=table,
        quality=quality([(t,y,q) for t,y,q,_,_ in measured]),
        source=pins(['validation_seal.json']))
    src.save_json(HERE/'validation.json',result)
    print(result['quality'],result['selected'])
    print([(k,v['hit5'],v['hit3'],v['median_m'],v['used']) for k,v in table.items()])
if __name__=='__main__':validate()
