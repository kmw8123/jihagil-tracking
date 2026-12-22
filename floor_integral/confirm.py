"""Only accept an additional vertical event near a compatible trained connector."""
import numpy as np
import json
from concurrent.futures import ProcessPoolExecutor
from .model import HERE
from .run import (slots,load_geo,proposals,strip,record,files,connections,locate,xy_options,
                  summary,evaluate,checksum,dump,freeze)
from paired.landings import correction

def reconcile(base,aux,position,levels,links):
    """Commit a non-duplicate auxiliary proposal only from an observed portal."""
    z=position[:,0]+1j*position[:,1]
    levels=np.asarray(levels)
    out=np.array(base,copy=True)
    current=base[0]
    last=-1000
    for i in range(1,len(base)):
        if base[i]!=base[i-1]:
            # A delayed main confirmation is absolute, never an additional step.
            current=base[i]
            last=i
        elif aux[i]!=aux[i-1] and i-last>=24 and current==aux[i-1]:
            refs=links.get((current,aux[i]))
            if refs and aux[i] in levels and np.isfinite(z[max(0,i-24):i+1]).all():
                endpoint=correction(z,i,refs,12.)
                if endpoint and abs(z[i]-endpoint[1])<=7.:
                    current=aux[i]
                    last=i
        out[i]=current
    return out

def locate_all(o,d,start,g,links):
    m,state=strip(o,d)
    fl=proposals(m,start,g)
    def run(seq):
        return locate({**state,'floor':seq},g,links,start[3],**xy_options())[0]
    paths={'v3':run(fl['v3'])}
    fused=reconcile(fl['v3'],fl['integral'],paths['v3'],g['levels'],links)
    paths['hybrid']=paths['v3'] if np.array_equal(fused,fl['v3']) else run(fused)
    return paths

def report(t,y,g,paths):
    result={}
    for name,p in paths.items():
        e=evaluate(t,p,y,g['origin'])
        f=p[t.searchsorted(y[1:,0],side='right')-1,2]
        f=np.where(np.isfinite(e[:,0]),f,np.nan)
        actual=np.diff(y[:,3])
        diff=np.diff(np.r_[y[0,3],f])
        ok=np.isfinite(diff)
        changed=actual!=0
        details=np.column_stack([ok&~changed&(diff!=0),ok&changed&(diff==0),
            ok&changed&(actual*diff<0),ok&changed&(actual*diff>0)&(diff!=actual),
            ok&changed&(diff==actual),~ok])
        result[name]=np.column_stack([e,details])
    return result

def compare(rows):
    from paired.revision import discordance
    from paired.score import tables
    keys=sorted(set().union(*(set(m) for m,r in rows)))
    methods=rows[0][1].keys()
    output={}
    detail=['false_switch','missed_switch','opposite','wrong_amount','exact_delta','unscored_delta']
    for key in keys:
        pool=[(m[key],r) for m,r in rows if key in m and m[key].any()]
        if not pool:continue
        data={n:np.vstack([q[n][s] for s,q in pool]) for n in methods}
        group={n:dict(tables(v[:,:3]),**dict(zip(detail,map(int,v[:,3:].sum(0))))) for n,v in data.items()}
        group['delta']=discordance(data['v3'][:,:3],data['hybrid'][:,:3])
        output[key]=group
    return output

def one(job):
    assert job[1]=='validation'
    year=job[0]
    _,o,d,s,_,_=record(job)
    g=load_geo(year)
    paths=locate_all(o,d,s,g,connections(year))
    y=np.load(files(job)[1],allow_pickle=False)
    natural=not np.isfinite(o['p'][0])
    allrows=np.ones(len(y)-1,bool)
    change=np.diff(y[:,3])!=0
    later=(y[1:,0]-s[0])>60
    group='natural' if natural else 'masked'
    masks={'all':allrows,'change':change,year:allrows,group:allrows,'later':later,
            group+'_change':change,year+'_change':change,'multi':abs(np.diff(y[:,3]))>1}
    if year!='2022':masks['others']=allrows
    if year in ('2019','2020'):masks['documented_stairs']=change
    return masks,report(o['t'],y,g,paths)

def save(records,name):
    file=HERE/name
    if file.exists():assert json.loads(file.read_text())==records
    else:dump(file,records)
    for k,r in records.items():
        if k in ('all','natural','change','others','documented_stairs','natural_change','later'):
            print(k,r['v3']['references'],[(m,v['floor_count'],v['pass5'],v['pass3']) for m,v in r.items() if m!='delta'])

if __name__=='__main__':
    assert freeze()==json.loads((HERE/'lock.json').read_text())
    manifest={f:checksum(HERE/f) for f in ('confirm.py','CONFIRM.md','lock.json')}
    path=HERE/'lock_confirm.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:dump(path,manifest)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=compare(list(pool.map(one,slots('validation'))))
    base=json.loads((HERE/'validation.json').read_text())
    for key in ('all','natural','change','others'):assert base[key]['v3']==data[key]['v3']
    save(data,'confirm.json')
