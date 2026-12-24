"""Train a gyro frame prior from short floor segments, and an AHRS teacher."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .model import fit,check,old,unit,hidden,recover
from .run import group,errors
from .data import HERE,ROOT,fingerprint,jobs,load,paths,digest,truth,save


def stamps():
    names=('attitude_gap/backup.py','attitude_gap/BACKUP.md','attitude_gap/aggregate.json')
    return {**fingerprint(),**{f:sha256((ROOT/f).read_bytes()).hexdigest() for f in names}}


def local(points,origin):
    return (points[...,1]-origin[1])*111320.*np.cos(np.deg2rad(origin[0]))+1j*(points[...,0]-origin[0])*111320.


def training_cloud(y,origin):
    z=local(y[:,1:3],origin)
    result=defaultdict(list)
    for i,dx in enumerate(np.diff(z)):
        if y[i,3]==y[i+1,3] and 1.<=abs(dx)<=40.:
            result[y[i,3]].append(np.linspace(z[i],z[i+1],1+int(np.ceil(2.*abs(dx)))))
    return result


def align(v,start,tree):
    """Score candidate rotations from the prefix only. Never rewrite earlier steps."""
    check(v.ndim==1 and len(v) and np.isfinite(v).all() and np.isfinite(start),'Invalid displacement')
    if tree is None:
        return np.ones(len(v),complex)
    n=min(len(v),120)
    turns=np.exp(1j*np.deg2rad(np.arange(0.,360.,5.)))
    path=np.cumsum(v[:n])
    samples=start+turns[None,:]*path[:,None]
    distance=tree.query(np.stack((samples.real,samples.imag),axis=-1),workers=1)[0]
    penalty=np.minimum(4.,np.log1p((distance/2.5)**2))
    evidence=(abs(path)>=2.)&(abs(v[:n])>=.15)
    cost=np.cumsum(evidence[:,None]*penalty,axis=0)
    best=turns[cost.argmin(1)]
    return np.pad(best,(0,len(v)-n),mode='edge')


def train(speed,src):
    h=sha256()
    ref={}
    cells=defaultdict(list)
    rows=[]
    for job in jobs('train'):
        y,_,i=job
        d,step,a,s,_=load(job,h,speed,False)
        target,use=old(d,a)
        pick=use&(step>=.2)&d['mag']
        if pick.any():
            rows.append((d['x'][pick],target[pick]))
        with np.load(paths(job)[0],allow_pickle=False) as f:
            marks=f['POSI']
        digest(h,marks)
        origin=ref.setdefault(y,s[1:3])
        for level,parts in training_cloud(marks,origin).items():
            cells[(y,level)].extend(parts)
        if not i:
            print('Train',y,flush=True)
    w=fit(rows)
    index={}
    for key,v in cells.items():
        z=np.unique(np.concatenate(v))
        index[key]=cKDTree(np.c_[z.real,z.imag])
    fixed=json.loads((HERE/'model.json').read_text('utf8'))
    check(h.hexdigest()==fixed['train_inputs'] and src==stamps(),'Different training set')
    doc=dict(source=src,train_inputs=h.hexdigest(),walks=len(rows),rows=sum(len(x) for x,_ in rows),
             cloud_levels=len(index),support=sum(t.n for t in index.values()),coefs=np.c_[w.real,w.imag].tolist())
    save('teacher.json',doc)
    print('Teacher',w,flush=True)
    return w,ref,index


def freeze(speed,w,ref,index):
    h=sha256()
    frozen={}
    for job in jobs('validation'):
        yr,_,i=job
        d,step,a,s,c=load(job,h,speed,False)
        head,good=old(d,a)
        origin=local(s[1:3],ref[yr])
        prev=d['rel']
        tree=index.get((yr,s[3]))
        offset=align(step*prev,origin,tree)
        n=min(55,len(step))
        np.testing.assert_array_equal(align((step*prev)[:n],origin,tree),offset[:n])
        cases={}
        if len(a):
            for k,raw in [('blind',a[:0]),('periodic',a[~hidden(a[:,0]-s[0])])]:
                heads,ok=recover(d,raw,w,1+0j)
                pick=(step>=.2)&good
                if k=='periodic':
                    pick&=~ok&hidden(d['t']-s[0])
                cases[k]=heads,pick
        cases['natural' if not len(a) else 'no_compass']=(
            dict(direct=prev,contour=prev*offset),good&(step>=.2))
        output={}
        for name,(heads,pick) in cases.items():
            traj={k:np.cumsum(step*z) for k,z in heads.items()}
            angle={k:abs(np.angle(z[pick]*head[pick].conj(),deg=True)) for k,z in heads.items()}
            digest(h,*traj.values())
            output[name]=(traj,angle)
        frozen[job]=d['t'],s,output
        if not i:
            print('Frozen',yr,flush=True)
    return frozen,h.hexdigest()


def main():
    src=stamps()
    with np.load(ROOT/'models/ipin2025/speed.npz',allow_pickle=False) as f:
        speed=dict(f)
    w,ref,index=train(speed,src)
    coefs=sha256((HERE/'teacher.json').read_bytes()).hexdigest()
    frozen,draw=freeze(speed,w,ref,index)
    check(len(frozen)==63 and stamps()==src,'Frozen records changed')
    h=sha256()
    groups=defaultdict(list)
    for job,(t,s,out) in frozen.items():
        y,z=truth(job,s,h)
        for k,(values,angle) in out.items():
            groups[k].append((len(t),0,errors(t,values,y,z),angle))
    first=json.loads((HERE/'aggregate.json').read_text('utf8'))
    check(first['scoring_inputs']==h.hexdigest(),'Different markers')
    results={}
    for k,r in groups.items():
        v=group(r)
        v.pop('active')
        for key in ('walks','marks','ticks','direct'):
            check(v[key]==first['conditions'][k][key],'Different control')
        if 'magnetic' in v:
            check(v['magnetic']==first['conditions'][k]['magnetic'],'Different fixed fusion')
        results[k]=v
        print(k,[(x,d['pass5'],d['segment_mean'],d['median_deg'])
                 for x,d in v.items() if isinstance(d,dict)],flush=True)
    save('supplement.json',dict(source={**src,'attitude_gap/teacher.json':coefs},
         inputs_and_predictions=draw,scoring_inputs=h.hexdigest(),results=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
