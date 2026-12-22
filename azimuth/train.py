"""IPIN development-only experiment. Reads no scoring archive, references or scores."""
from pathlib import Path
import os,sys,hashlib,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from azimuth.model import NAMES,basis,adjust
from tracking.motion import predict,DT
from tracking.train import xy
YEARS=('2020','2022','2025')
EXPECT={'train':[78,89,72],'validation':[13,24,2]}
LOCAL=Path(os.environ.get('JIHAGIL_DATA',ROOT.parent/'station-guide/research/tracking-95-cache'))
SPEED=ROOT/'models/ipin2025/speed.npz'
SIZE={'constant':1,'axis':4,'gain':6,'full':8}
wrap=lambda x:np.angle(np.exp(1j*x))

def chord(turn,speed,start,end):
    # The most recent integrated step at each reference time.
    v=speed*DT*np.exp(1j*(np.cumsum(turn)-.5*turn))
    c=np.r_[0.,np.cumsum(v)]
    return v,c[end]-c[start]

def trajectory(a,g,y,obs,model):
    raw={'ACCE':a,'GYRO':g}
    t=obs['t']
    turn,X=basis(raw,y[0,0],obs)
    speed=predict(obs,model)
    pos=xy(y,y[0,1:3])
    d=np.diff(pos[:,0]+1j*pos[:,1])
    duration=np.diff(y[:,0])
    midway=y[:-1,0]+.5*duration
    split=np.searchsorted(t,y[:,0],side='right')
    start,end=split[:-1],split[1:]
    count=np.diff(split)
    valid=np.diff(np.r_[0,np.cumsum(obs['valid'].astype(int))][split])
    keep=((np.diff(y[:,3])==0)&(duration>=3)&(duration<=125)&(abs(d)>=4)&
          (abs(d)<=duration*3)&(valid>=.92*duration/DT)&(valid>=.92*count))
    i,j=start[keep],end[keep]
    return dict(turn=turn,X=X,speed=speed,ref=d[keep],time=midway[keep],start=i,end=j)

def loader(part,model):
    if part not in EXPECT:raise ValueError('Only train and validation permitted')
    records={}
    for year,number in zip(YEARS,EXPECT[part]):
        paths=sorted((LOCAL/year/part).glob('*.npz'))
        if len(paths)!=number:raise ValueError('Incomplete development split')
        items=[]
        for p in paths:
            with np.load(p,allow_pickle=False) as raw,np.load(LOCAL/year/'features'/p.name,allow_pickle=False) as data:
                obs={k:data[k] for k in ['X','t','valid']}
                a,g,y=raw['ACCE'],raw['GYRO'],raw['POSI']
            assert np.allclose(obs['t'],y[0,0]+DT*np.arange(1,len(obs['t'])+1),atol=1e-5,rtol=0)
            rec=trajectory(a,g,y,obs,model)
            if not items:
                # Guard against future readings changing earlier continuous features.
                stop=min(40,len(obs['t']))
                early=obs['t'][:stop]
                short={k:d[d[:,0]<=early[-1]] for k,d in [('ACCE',a),('GYRO',g)]}
                prefix,b=basis(short,y[0,0],{'t':early})
                np.testing.assert_allclose(rec['turn'][:stop],prefix,atol=1e-8)
                np.testing.assert_allclose(rec['X'][:stop],b,atol=1e-8)
            items.append(rec)
        records[year]=items
        print(part,year,len(items),'sessions',sum(len(r['ref']) for r in items),'chords',flush=True)
    return records

def design(r):
    # d arg(sum v) / db = Re(sum[v * d(theta)/db] / sum v).
    x=r['X']
    i,j=r['start'],r['end']
    v,z=chord(r['turn'],r['speed'],i,j)
    J=np.cumsum(x,axis=0)-.5*x
    c=np.vstack((np.zeros(len(NAMES)),np.cumsum(v[:,None]*J,axis=0)))
    stable=(abs(z)>=2.)&(abs(z)>=.2*abs(r['ref']))
    D=np.real((c[j]-c[i])[stable]/z[stable,None])
    target=np.angle((r['ref']*z.conjugate())[stable])
    # Translation and global rotation cancel when taking pairwise differences.
    s,t=np.triu_indices(len(target),1)
    return D[t]-D[s],wrap(target[t]-target[s])

def fit_data(train):
    x=[];y=[];w=[];counts={}
    for year,rows in train.items():
        groups=pairs=0
        for r in rows:
            X,Y=design(r)
            if not len(Y):continue
            x.append(X);y.append(Y);w.append(np.full(len(Y),1/len(Y)))
            groups+=1;pairs+=len(Y)
        counts[year]=dict(sessions=groups,pairs=pairs)
    weights=np.concatenate(w)
    return np.vstack(x),np.concatenate(y),weights/weights.sum(),counts

def robust(X,y,weight,size,lam):
    x=X[:,:size]
    theta=np.zeros(size)
    for _ in range(24):
        error=wrap(y-x@theta)
        q=weight*np.minimum(1.,np.deg2rad(12)/np.maximum(1e-8,abs(error)))
        H=x.T@(q[:,None]*x)+lam*np.eye(size)
        update=np.linalg.solve(H,x.T@(q*error)-lam*theta)
        theta+=update
        if np.max(abs(update))<1e-8:break
    return np.pad(theta,(0,len(NAMES)-size))

def error(r,coeff):
    if len(r['ref'])<2:return np.empty((0,2))
    t=adjust(r['turn'],r['X'],coeff)
    _,z=chord(t,r['speed'],r['start'],r['end'])
    v=z*r['ref'].conjugate()
    e=np.degrees(np.angle(v[1:]*v[:1].conjugate()))
    e[(abs(z[1:])<.05)|(abs(z[0])<.05)]=180.
    return np.c_[r['time'][1:]-r['time'][0],abs(e)]

def summary(e):
    if not len(e):return dict(n=0)
    return dict(n=len(e),mean=float(np.mean(e)),median=float(np.median(e)),
                p90=float(np.percentile(e,90)),within_15=float(np.mean(e<=15)))

def compare(records,coeff):
    result={}
    for year,rows in records.items():
        errors=[error(r,coeff) for r in rows]
        E=np.vstack(errors)
        report={'sessions':len(rows),'scorable':sum(len(g)>0 for g in errors)}
        for lag in [0,60,180,300]:
            report[str(lag)]=summary(E[E[:,0]>=lag,1])
        result[year]=report
    for lag in ['0','60']:
        result['balanced_'+lag]=float(np.mean([result[k][lag]['mean'] for k in YEARS]))
    return result

def delta_count(records,coeff):
    counts={}
    for year,rows in records.items():
        gains=[]
        for r in rows:
            old=error(r,np.zeros(len(NAMES)))
            new=error(r,coeff)
            keep=old[:,0]>=60
            if keep.any():gains.append(np.mean(old[keep,1]-new[keep,1]))
        counts[year]=dict(n=len(gains),improved=int(np.sum(np.array(gains)>0)),
            mean_change_deg=float(np.mean(gains)))
    return counts

def choose(base,stats):
    ok=[k for k,r in stats.items() if r['balanced_0']<=base['balanced_0']+.5 and
        all(r[yr]['60']['mean']<=base[yr]['60']['mean']+1. for yr in YEARS)]
    select=min(ok or list(stats),key=lambda k:stats[k]['balanced_60'])
    enabled=bool(ok and stats[select]['balanced_60']<=base['balanced_60']-.5)
    return select,enabled,ok

def save(name,doc):
    (HERE/name).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n',encoding='utf8')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    speed=dict(np.load(SPEED))
    train=loader('train',speed)
    x,y,w,counts=fit_data(train)
    del train
    coeff={f'{family}_{lam}':robust(x,y,w,k,lam) for family,k in SIZE.items()
           for lam in [.001,.01]}
    val=loader('validation',speed)
    base=compare(val,np.zeros(len(NAMES)))
    stats={k:compare(val,v) for k,v in coeff.items()}
    key,enabled,safe=choose(base,stats)
    print('selected',key,'enabled',enabled)
    for name,q in [('baseline',base),*stats.items()]:
        print(name,round(q['balanced_0'],3),round(q['balanced_60'],3),
              [round(q[yr]['60']['mean'],3) for yr in YEARS])
    save('weights.json',dict(names=NAMES,candidate=key,enabled=enabled,coeff=coeff[key].tolist()))
    result=dict(training=counts,total_pairs=len(y),speed_sha256=sha(SPEED),
        validation=dict(baseline=base,candidates=stats),coeff={k:v.tolist() for k,v in coeff.items()},
        safe=safe,candidate=key,enabled=enabled,session_gains=delta_count(val,coeff[key]),
        files={p.name:hashlib.sha256(p.read_text(encoding='utf8').encode('utf8')).hexdigest()
               for p in (HERE/'PLAN.md',HERE/'model.py',HERE/'train.py',HERE/'weights.json')})
    save('validation.json',result)

if __name__=='__main__':main()
