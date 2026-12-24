"""Replay identical archived motion-only training grids through two displays."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import survey as sv
from path_align import cache
from route_transfer import online_check

HERE=Path(__file__).resolve().parent
YEARS=('2018','2019','2020','2022','2025')
KEYS=('t','v','phone_s','phone_z','phone_q','phone_view','fold')


def check(ok,message):
    if not ok:
        raise ValueError(message)


def version():
    names=('PLAN.md fixed.py ../history_rank/survey.py ../history_rank/survey.json '
           '../route_transfer/online_check.py ../route_transfer/online.py ../route_transfer/train.py '
           '../route_transfer/infer.py ../route_transfer/field.py ../magnetic_visits/locate.py '
           '../future_risk/held.py ../future_risk/held.json ../path_align/train-phone.json '
           '../path_align/cache.py ../wall_field/control.py ../stride_field/records.py '
           '../sequence_match/samples.py ../corridor_bank/crossfit.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in names.split()}


def restricted(site,i):
    check(site in YEARS and type(i) is int and 0<=i<sv.rt.p.N[site],'Training only')


def get(site,i,index):
    restricted(site,i)
    fn=sv.file(site,i)
    check(sv.digest(fn)==index[fn.name],'Changed training stream')
    with np.load(fn,allow_pickle=False) as f:
        return {k:f[k] for k in KEYS}


def displays(t,v,s,z,q):
    n=len(t)
    check(n and t.shape==v.shape==(n,) and s.shape==(n,3) and z.shape==q.shape==((n+1)//2,8)
          and np.isfinite(t).all() and (abs(np.diff(t)-.5)<1.e-6).all() and np.isfinite(v).all()
          and np.isfinite(z).all() and ((q>=0.)&(q<=1.)).all()
          and (np.isfinite(s).all(1)|np.isnan(s).all(1)).all(),'Invalid display inputs')
    out={'prior':s}
    used={}
    for mode in ('phone','research'):
        a,mask=online_check.replay(mode,s,v,dict(z=z,score=q))
        np.testing.assert_array_equal(a[:,2],s[:,2])
        np.testing.assert_array_equal(a[0],s[0])
        out[mode]=a
        used[mode]=int(mask.sum())
    return out,Counter(used)


def replay(data,test_prefix):
    check(set(data)==set(KEYS),'Unexpected input field')
    inputs=tuple(data[k] for k in KEYS[:5])
    out,used=displays(*inputs)
    np.testing.assert_array_equal(out['phone'],data['phone_view'])
    if test_prefix:
        n=len(data['t'])//2
        k=(n+1)//2
        small,_=displays(*(x[:n] for x in inputs[:3]),*(x[:k] for x in inputs[3:]))
        for key in out:
            np.testing.assert_array_equal(out[key][:n],small[key])
    return out,used


def grade(t,views,y,truth):
    k=t.searchsorted(y[:,0],side='right')-1
    check((k>=0).all() and (y[:,0]-t[k]<=.501).all() and np.isfinite(truth).all()
          and len(k)==len(truth) and (np.diff(y[:,0])>0).all(),'Bad clock')
    errors={}
    for name,path in views.items():
        np.testing.assert_array_equal(path[:,2],views['prior'][:,2])
        item=path[k]
        same=item[:,2]==y[:,3]
        valid=np.isfinite(item).all(1)
        d=abs(item[:,0]+1j*item[:,1]-truth)
        errors[name]=(same&valid,d,valid)
    scores={}
    for name,(same,d,valid) in errors.items():
        success=same&(d<=5)
        row=Counter(walks=1,ticks=len(t),marks=len(k),pass3=int((same&(d<=3)).sum()),
                    pass5=int(success.sum()),far=int((same&(d>15)).sum()),wrong_floor=int((valid&~same).sum()),
                    missing=int((~valid).sum()))
        for ref in ('phone','held'):
            correct=(errors[ref][0]&(errors[ref][1]<=5.))
            row['gain_vs_'+ref]=int((~correct&success).sum())
            row['loss_vs_'+ref]=int((correct&~success).sum())
        scores[name]=row
    return scores


def combine(rows):
    stats={s:{} for s in YEARS}
    all_scores={}
    for (s,i),(t,views,y,truth) in rows.items():
        restricted(s,i)
        for name,c in grade(t,views,y,truth).items():
            stats[s].setdefault(name,Counter()).update(c)
            all_scores.setdefault(name,Counter()).update(c)
    original=cache.read('../future_risk/held')['total']['phone']
    check(all(original[k]==all_scores['held'][k] for k in ('marks','pass3','pass5')),'Changed control')
    for name,c in all_scores.items():
        check((c['walks'],c['ticks'],c['marks'])==(311,139021,4032),'Coverage')
        for ref in ('phone','held'):
            check(c['pass5']==all_scores[ref]['pass5']+c['gain_vs_'+ref]-c['loss_vs_'+ref],
                  'Incorrect paired totals')
    return dict(all=all_scores,sites=stats)


def write(name,doc):
    file=HERE/(name+'.json')
    if file.exists():
        check(json.loads(file.read_text('utf8'))==doc,'Changed result')
    else:
        with file.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(doc,stream,indent=2,allow_nan=False)
            stream.write('\n')


def main():
    src=version()
    meta=sv.ready()
    rows={}
    usage=Counter()
    groups=set()
    for s,i,w in cache.walks('phone',True):
        d=get(s,i,meta['files'])
        check(not w['pulse'].any() and (s,i) not in rows,'Unexpected receiver or duplicate')
        for k in ('t','v'):
            np.testing.assert_array_equal(d[k],w[k])
        group=s,int(d['fold'])
        out,count=replay(d,group not in groups)
        groups.add(group)
        usage.update(count)
        out['held']=w['base']
        rows[s,i]=(w['t'],out,w['marks'],w['truth'])
        if not i:
            print('Fixed',s,flush=True)
    summary=combine(rows)
    check(src==version() and meta==sv.ready(),'Source changed')
    print(summary['all'],flush=True)
    write('fixed',dict(source=src,training_digest=meta['training'],prefix_checks=len(groups),
                       updates=usage,**summary))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
