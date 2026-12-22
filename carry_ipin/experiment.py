"""One-way train, freeze, then validation using existing precomputed development caches."""
import os,sys,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from carry_ipin.model import candidates,design,combine,ARMS,np
from scipy.optimize import minimize
BASE=Path(os.environ.get('JIHAGIL_DATA',ROOT.parent/'station-guide/research/tracking-95-cache'))
COUNTS={'2018':(22,15),'2019':(50,9),'2020':(78,13),'2022':(89,24),'2025':(72,2)}


def files(year,part,index):
    j=('train','validation').index(part)
    if not 0<=index<COUNTS[year][j]:
        raise ValueError('out of development split')
    folder=BASE/'heldout_sources' if year=='2018' else BASE
    tag=('pretrain','motion')[j]
    return (folder/year/part/f'{part}-{index:03}.npz',
            BASE/'snapshots26'/year/f'{tag}-{index:03}.npz')


def track(year,part,index):
    raw,cache=files(year,part,index)
    with np.load(cache,allow_pickle=False) as z:
        t,v,start,origin=[z[k] for k in ('t','v','start','origin')]
    with np.load(raw,allow_pickle=False) as z:
        acc,gyr=z['ACCE'],z['GYRO']
        out,ok=candidates(acc,gyr,t,v,start[0])
        if index==0 and part=='train':
            k=min(45,len(t))
            cut=t[k-1]
            sub,mask=candidates(acc[acc[:,0]<=cut],gyr[gyr[:,0]<=cut],t[:k],v[:k],start[0])
            np.testing.assert_allclose(sub,out[:k],rtol=0,atol=2e-5)
            np.testing.assert_array_equal(mask,ok[:k])
        p=z['POSI']
    np.testing.assert_allclose(start,p[0],rtol=0,atol=1e-6)
    xy=(p[:,[2,1]]-origin[::-1])*[111320*np.cos(np.deg2rad(origin[0])),111320]
    ref=xy[:,0]+1j*xy[:,1]
    stop=np.searchsorted(t,p[:,0],side='right')
    dt=np.diff(p[:,0])
    same=np.diff(p[:,3])==0
    age=p[1:,0]-np.r_[start[0],t][stop[1:]]
    return out,ok,ref,stop,dt,same,age


def integrate(x,stop):
    return np.concatenate((np.zeros_like(x[:1]),np.cumsum(x,axis=0)),axis=0)[stop]


def examples(record):
    out,ok,ref,stop,dt,same,_=record
    X,f=design(out,ok)
    fraction=np.diff(integrate(ok.astype(int),stop))/np.maximum(1,np.diff(stop))
    target=abs(np.diff(ref))
    keep=(dt>=3)&(dt<=90)&same&(target>=5)&(target<=3.8*dt)&(fraction>=.8)
    delta=np.diff(integrate(np.column_stack((X,f)),stop),axis=0)
    return np.column_stack((delta,target,dt))[keep]


def fit(data,kind):
    X,f=data[:,:8],data[:,8]
    target,dt=data[:,9].real,data[:,10].real
    prior=np.array([1.,0.,0.,0.]*2)
    matrix={'base_scale':np.eye(8)[:,[0,4]],'common':np.vstack([np.eye(4)]*2),
            'gated':np.eye(8)}[kind]
    def loss(b):
        beta=matrix@b
        r=(abs(f+X@beta)-target)/dt
        return np.mean(.25**2*(np.sqrt(1+(r/.25)**2)-1))+.001*np.sum((beta-prior)**2)
    def constraint(b):
        a=(matrix@b).reshape(2,4).sum(1)
        return np.r_[a-.6,1.45-a]
    b0=np.linalg.lstsq(matrix,prior,rcond=None)[0]
    opt=minimize(loss,b0,method='SLSQP',bounds=[(0,1.45)]*len(b0),
                 constraints={'type':'ineq','fun':constraint},options={'ftol':1e-12,'maxiter':500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return (matrix@opt.x).tolist()


def save(name,payload):
    (HERE/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n',
                           encoding='utf8',newline='\n')


def hashes():
    sources=[HERE/k for k in ('PLAN.md','model.py','experiment.py')]
    sources+=[ROOT/'carry_distance'/k for k in ('model.py','history.py','weights.json','history_weights.json')]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def train():
    data=[]
    counts={}
    for year,(n,_) in COUNTS.items():
        rows=[examples(track(year,'train',i)) for i in range(n)]
        counts[year]=dict(records=n,used_records=sum(bool(len(x)) for x in rows),intervals=sum(map(len,rows)))
        print(year,counts[year],flush=True)
        data.extend(rows)
    batch=np.vstack(data)
    weights={k:fit(batch,k) for k in ARMS[4:]}
    lock=dict(counts=counts,weights=weights,sources=hashes())
    save('fit.json',lock)
    print(weights,flush=True)
    return lock


if __name__=='__main__':
    if sys.argv[1:]==['train']:
        train()
    elif sys.argv[1:]==['validation']:
        from carry_ipin.evaluate import evaluate
        lock=json.loads((HERE/'fit.json').read_text(encoding='utf8'))
        if lock['sources']!=hashes():
            raise ValueError('source mismatch, retrain')
        evaluate(lock['weights'])
    else:
        raise SystemExit('Select train or validation')
