"""Estimate the preceding second's 2-D movement relative to integrated phone yaw."""
from pathlib import Path
import os,sys,hashlib,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from scipy.signal import lfilter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from carry_transfer import positions as pos
tr=pos.tr
START=pos.START
SEED=9143
GROUPS={'base':tr.CAL,'expanded':tr.CAL+tr.OTHER}

def plane_features(a,g):
    # Rotate apparent gravity into a gyro-defined frame before smoothing.
    t=g[:,0];dt=np.diff(t,prepend=t[0])
    R=pos.rotations(g[:,1:]*dt[:,None])
    ix=np.searchsorted(a[:,0],t,side='right')-1
    raw=a[np.maximum(ix,0),1:]
    raw[ix<0]=0
    acc=(R@raw[...,None])[...,0]
    up=pos.unit(lfilter([.01],[1,-.99],acc,axis=0))
    # Forward is camera -Z. Positive lateral is +90 degrees in the X + iZ convention.
    right=pos.unit(np.cross(-R[:,:,2],up))
    forward=np.cross(up,right)
    dot=lambda x,y:np.sum(x*y,axis=1)
    vertical=dot(acc,up)-9.80665
    planar=dot(acc,forward)+1j*dot(acc,right)
    spin=dot(g[:,1:],(R.transpose(0,2,1)@up[...,None])[...,0])
    return vertical,planar,spin,pos.norm(g[:,1:]),dot(-R[:,:,2],up)

def inputs(a,g,ends):
    """All samples in a row are timestamped at or before the row's end."""
    if ends[-1]>min(a[-1,0],g[-1,0]):raise ValueError('Short sensor coverage')
    if max(np.diff(a[:,0]).max(),np.diff(g[:,0]).max())>.04:raise ValueError('Gap')
    assert ends[0]>=START+1 and np.all(np.diff(ends)>0)
    theta=pos.angles(a,g)['legacy']
    start=np.searchsorted(g[:,0],START,side='right')-1
    phase=np.exp(1j*(theta-theta[start]))
    idx=np.searchsorted(g[:,0],ends[:,None]-np.arange(199,-1,-1)[None,:]/50,side='right')-1
    if np.min(idx)<0:raise ValueError('Insufficient prehistory')
    z,h,spin,rate,tilt=plane_features(a,g)
    absolute=phase[idx[:,-1]]
    direction=phase[idx]*absolute.conjugate()[:,None]
    acc=h[idx]*direction
    vectors=[]
    def add(*args):
        for u in args:
            vectors.append(u.real)
            if np.iscomplexobj(u):vectors.append(u.imag)
    def rms(q):return np.sqrt(np.mean(abs(q)**2,axis=1))
    for n in [50,100,200]:
        az=z[idx[:,-n:]]
        ax=acc[:,-n:]
        u=direction[:,-n:]
        av=az-az.mean(axis=1,keepdims=True)
        ah=ax-ax.mean(axis=1,keepdims=True)
        s=spin[idx[:,-n:]]
        w=rate[idx[:,-n:]]
        pitch=tilt[idx[:,-n:]]
        add(u.mean(1),u[:,0],s.mean(1),s.std(1),w.mean(1),w.std(1),
            pitch.mean(1),pitch.std(1),az.mean(1),ax.mean(1),rms(av),rms(ah),
            rms(np.diff(av,axis=1)),rms(np.diff(ah,axis=1)),
            (ah**2).mean(1)/(.01+rms(ah)**2))
        # Lagged covariance and cross-correlation capture horizontal/vertical gait phase.
        for lag in [-12,-6,-3,0,3,6,12]:
            k=max(0,lag);l=max(0,-lag)
            p=ah[:,k:n-l];q=av[:,l:n-k]
            cross=np.mean(p*q,axis=1)
            add(cross/(.10+rms(ah)*rms(av)))
        for lag in [10,20,25,30]:
            add(np.mean(av[:,lag:]*av[:,:-lag],axis=1)/(.10+np.mean(av**2,axis=1)))
        # Coherent gait frequency within this completed window, not a future stride.
        freq=np.arange(1.1,2.61,.15)
        basis=np.exp(-2j*np.pi*freq[None,:]*np.arange(n)[:,None]/50)
        vz=av@basis/n
        peak=np.argmax(abs(vz),axis=1)
        rows=np.arange(len(ends))
        pc=basis.T[peak]
        va=vz[rows,peak]
        vh=np.mean(ah*pc,axis=1)
        vr=np.mean(ah*np.conjugate(pc),axis=1)
        add(freq[peak],abs(va),vh*va.conjugate()/(.05+abs(va)**2),
            vr*va/(.05+abs(va)**2))
    x=np.column_stack(vectors)
    if not np.isfinite(x).all():raise ValueError('Invalid motion input')
    return x,absolute

def observations(seq,training=False,delay=tr.OFFSET):
    a,g=tr.read(seq,['acc','gyro'])
    ends=np.arange(START+1,int(min(a[-1,0],g[-1,0]))+.01,.25 if training else 1.)
    x,u=inputs(a,g,ends)
    test=ends<=22
    x0,u0=inputs(a[a[:,0]<22.05],g[g[:,0]<22.05],ends[test])
    np.testing.assert_allclose(x[test],x0,atol=1e-7)
    np.testing.assert_allclose(u[test],u0,atol=1e-7)
    # Only sensor-based features, yaw and steps cross the runtime boundary.
    _,step=pos.step_traces(a,g,ends)
    gt,=tr.read(seq,['gt'])
    gt[:,0]-=delay
    initial=pos.prev(gt,[START])
    yaw=pos.heading(initial)[0]
    origin=pos.horizontal(initial)[0]
    xy=pos.horizontal(pos.prev(gt,ends))
    previous=pos.horizontal(pos.prev(gt,ends-1))
    target=(xy-previous)/(yaw*u)
    return dict(x=x,phase=u,steps=step['legacy'],y=np.c_[target.real,target.imag],
                ref=(xy-origin)/yaw)

def fit(rows,kind):
    X=np.concatenate([r['x'] for r in rows])
    Y=np.concatenate([r['y'] for r in rows])
    mu=X.mean(0);sd=X.std(0).clip(min=1e-5)
    x=np.clip((X-mu)/sd,-6,6)
    if kind.startswith('ridge'):
        strength=float(kind.split('_')[1])
        cx=x-x.mean(0)
        W=np.linalg.solve(cx.T@cx+strength*len(x)*np.eye(x.shape[1]),cx.T@(Y-Y.mean(0)))
        layers=[(W,Y.mean(0)-x.mean(0)@W)]
    elif kind=='mlp':
        from sklearn.neural_network import MLPRegressor
        model=MLPRegressor(hidden_layer_sizes=(48,16),activation='relu',batch_size=128,
               random_state=SEED,learning_rate_init=.002,alpha=.1,max_iter=50,
               n_iter_no_change=8,tol=.00025,shuffle=True)
        model.fit(x,Y)
        layers=list(zip(model.coefs_,model.intercepts_))
    else:raise ValueError(kind)
    pack=lambda a:np.round(a,9).tolist()
    return dict(kind=kind,mean=pack(mu),std=pack(sd),
                layers=[[pack(W),pack(b)] for W,b in layers])

def predict(x,phase,steps,model):
    state=np.clip((x-np.array(model['mean']))/np.array(model['std']),-6,6)
    for j,(w,b) in enumerate(model['layers']):
        state=state@np.asarray(w)+np.asarray(b)
        if j+1<len(model['layers']):state=np.maximum(state,0.)
    v=(state[:,0]+1j*state[:,1])*phase
    v*=np.minimum(1.,2.5/np.maximum(1e-8,abs(v)))
    dx=np.diff(np.r_[0.,steps])
    # Below 5 cm estimated displacement, preserve the step estimate.
    orient=np.where(abs(v)>=.05,v/np.maximum(1e-8,abs(v))*abs(dx),dx)
    return dict(direct=np.cumsum(v),half=.5*(np.cumsum(v)+steps),
                learned_heading=np.cumsum(orient))

def measure(rows,paths):
    errors=[];angles=[];missing=0;counts=0
    for r,path in zip(rows,paths):
        if not np.isfinite(path).all():raise ValueError('Nonfinite prediction')
        truth=r['ref']
        errors.append(abs(path-truth))
        v=np.diff(np.r_[0.,truth])
        p=np.diff(np.r_[0.,path])
        moving=abs(v)>=.8
        valid=moving&(abs(p)>=.05)
        missing+=np.sum(moving&~valid);counts+=np.sum(moving)
        angles.extend(np.degrees(abs(np.angle((p*v.conjugate())[valid]))))
    return dict(**pos.summary(np.concatenate(errors)),moving=counts,direction_missing=missing,
         direction_median_deg=np.median(angles),direction_p90_deg=np.percentile(angles,90))

def save(name,value):
    (HERE/name).write_text(json.dumps(tr.clean(value),indent=2,allow_nan=False)+'\n',encoding='utf8')

def checks():
    names=['heading.py','PLAN.md','../carry_transfer/transfer.py',
        '../carry_transfer/positions.py','../carry/motion.py']
    return {name:hashlib.sha256((HERE/name).read_text(encoding='utf8').encode('utf8')).hexdigest()
            for name in names}

def train():
    if (HERE/'selection.json').exists():raise SystemExit('Frozen selection. Retrain in a separate copy.')
    if set(GROUPS['expanded'])&set(tr.VALID+tr.METRO):raise ValueError('Overlap')
    source=json.loads((HERE.parent/'carry_transfer/results.json').read_text(encoding='utf8'))
    for seq in GROUPS['expanded']+tr.VALID:
        assert tr.sensor_hash(seq)==source['sequence_arrays_sha256'][str(seq)]
    validation=[observations(s) for s in tr.VALID]
    development={s:observations(s,True) for s in GROUPS['expanded']}
    candidates={};models={};windows={}
    baseline=measure(validation,[r['steps'] for r in validation])
    for group,ids in GROUPS.items():
        train_rows=[development[s] for s in ids]
        windows[group]=sum(len(r['x']) for r in train_rows)
        for kind in ('ridge_0.3','ridge_3','mlp'):
            model=fit(train_rows,kind)
            models[group+'/'+kind]=model
            attempts=[predict(r['x'],r['phase'],r['steps'],model) for r in validation]
            for mode in attempts[0]:
                name='/'.join((group,kind,mode))
                q=measure(validation,[p[mode] for p in attempts])
                candidates[name]=q
                print(name,q['success5'],round(float(q['median_m']),3),flush=True)
    def order(k):
        v=candidates[k]
        return -v['success5'],v['median_m'],v['p90_m']
    winners={group:min([k for k in candidates if k.startswith(group+'/')],key=order)
             for group in GROUPS}
    overall=min(winners.values(),key=order)
    keep={name.rsplit('/',1)[0] for name in winners.values()}
    (HERE/'weights.json').write_text(json.dumps({k:models[k] for k in sorted(keep)},
                      separators=(',',':'),allow_nan=False),encoding='utf8')
    sha=hashlib.sha256((HERE/'weights.json').read_bytes()).hexdigest()
    save('selection.json',dict(seed=SEED,windows=windows,feature_count=development[1]['x'].shape[1],
         legacy=baseline,candidates=candidates,winners=winners,selected=overall,
         weights_sha256=sha,checksums=checks()))
    print('Selected',winners,overall)

def replay():
    selected=json.loads((HERE/'selection.json').read_text(encoding='utf8'))
    assert checks()==selected['checksums']
    assert hashlib.sha256((HERE/'weights.json').read_bytes()).hexdigest()==selected['weights_sha256']
    models=json.loads((HERE/'weights.json').read_text(encoding='utf8'))
    source=json.loads((HERE.parent/'carry_transfer/results.json').read_text(encoding='utf8'))
    for seq in tr.METRO:assert tr.sensor_hash(seq)==source['sequence_arrays_sha256'][str(seq)]
    results=dict(winners=selected['winners'],selected=selected['selected'])
    for delay,key in [(tr.OFFSET,'adjusted_300ms'),(0.,'provided_timestamps')]:
        records=[observations(seq,False,delay) for seq in tr.METRO]
        paths={'legacy_steps':[r['steps'] for r in records]}
        for name in selected['winners'].values():
            model,mode=name.rsplit('/',1)
            paths[name]=[predict(r['x'],r['phase'],r['steps'],models[model])[mode] for r in records]
        results[key]={}
        for name,traces in paths.items():
            metrics=measure(records,traces)
            results[key][name]=dict(pooled=metrics,metro11=measure(records[:1],traces[:1]),
                                    metro12=measure(records[1:],traces[1:]))
            print(key,name,tr.clean(metrics))
        assert results[key]['legacy_steps']['pooled']['success5']==(69 if delay else 65)
    save('regression.json',results)

if __name__=='__main__':
    if '--train' in sys.argv:train()
    else:replay()
