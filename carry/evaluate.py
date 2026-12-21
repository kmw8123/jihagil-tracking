"""Frozen test. Verify model, split, processing code and protocol before reading test."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import argparse,json,hashlib
import numpy as np
import fetch,dataset,motion
from fetch import HERE

FILES=('fetch.py','dataset.py','motion.py','runtime.py','train.py','evaluate.py','protocol.md',
       'validation.json','weights.json')
def read(name):return json.loads((HERE/name).read_text(encoding='utf8'))
def write(name,obj):
    (HERE/name).write_text(json.dumps(dataset.rounded(obj),allow_nan=False,indent=2)+'\n',encoding='utf8')

def checksums():
    def hashtext(name):
        data=(HERE/name).read_text(encoding='utf8').encode('utf8')
        return hashlib.sha256(data).hexdigest()
    return {name:hashtext(name) for name in FILES}

def describe(x):
    return dict(n=len(x),mean=np.mean(x),min=np.min(x),median=np.median(x),
                p90=np.percentile(x,90),max=np.max(x))

def summarize(y,p,sessions):
    result=dataset.metrics(y,p)
    result.update(sessions=len(sessions),path_gt_m=y.sum(dtype=float),
                  path_pred_m=p.sum(dtype=float))
    errors=[]
    blocks={}
    for length in [10,30,60]:
        residuals=[]
        at=0
        for info in sessions:
            n=info['n']
            err=p[at:at+n].astype(float)-y[at:at+n]
            if length==10:
                errors.append(abs(err.sum())/max(.001,float(y[at:at+n].sum(dtype=float))))
            residuals.extend(np.abs(err[:n//length*length].reshape(-1,length).sum(1)))
            at+=n
        if residuals:
            blocks[str(length)]=dict(**describe(residuals),within_5m=np.mean(np.array(residuals)<=5))
        assert at==len(y)
    result.update(block_abs_error_m=blocks,session_abs_relative_error=describe(errors))
    return result

def context(sessions):
    durations=[];w=[];h=[]
    move={1:[],4:[]}
    d0=[]
    for rec in sessions:
        P=np.vstack([rec['pos'][0,0],rec['pos'][:,-1]])
        durations.append(rec['t_s'])
        dw,dh=np.ptp(P,axis=0)
        w.append(dw);h.append(dh)
        for k in move:move[k].extend(motion.norm(P[k:]-P[:-k]))
        d0.extend(motion.norm(P[1:]-P[0]))
    return dict(duration_s=describe(durations),total_duration_s=sum(durations),
                x_span_m=describe(w),y_span_m=describe(h),
                displacement_1s_m=describe(move[1]),displacement_4s_m=describe(move[4]),
                origin_fixed_xy_error_m=describe(d0),origin_fixed_xy_within_3m=np.mean(np.array(d0)<=3),
                origin_fixed_xy_within_5m=np.mean(np.array(d0)<=5))

def by_category(y,p,sessions):
    categories={}
    offset=0
    for rec in sessions:
        c=rec['placement'];pace=rec['pace'];n=rec['n']
        groups=[c,'pace_'+pace]
        if c=='hand_hold':groups.append('hand_hold_'+pace)
        if c.endswith('_pocket'):groups.extend(['pockets','pockets_'+pace])
        for name in groups:categories.setdefault(name,[]).append((offset,rec))
        offset+=n
    out={}
    for name,items in sorted(categories.items()):
        idx=np.concatenate([np.arange(i,i+s['n']) for i,s in items])
        sub=dataset.metrics(y[idx],p[idx])
        sub.update(sessions=len(items),target_mean_m=y[idx].mean())
        out[name]=sub
    return out

def freeze():
    if (HERE/'lock.json').exists():raise SystemExit('Freeze already exists')
    checks=checksums()
    assert checks['weights.json']==read('validation.json')['weights_sha256']
    write('lock.json',checks)
    print('Frozen files',len(checks))

def evaluate():
    checks=read('lock.json')
    if checks!=checksums():raise SystemExit('Content differs from lock')
    fetch.fetch()
    meta=read('validation.json')
    assert fetch.partition_audit()==meta['partition']
    fetch.prepare('test')
    dataset.leakage_check(['train','val','test'])
    dataset.checks('test')
    S,Y,sessions=dataset.load('test')
    model=read('weights.json')
    P=motion.predict(S,model)
    assert np.isfinite(P).all() and len(Y)==len(P)
    # The exact same input windows are used for all baselines.
    result=dict(weights_sha256=checks['weights.json'],selected=meta['selected'],
                people=meta['partition']['test']['people'],context=context(sessions),
                model=summarize(Y,P,sessions),categories=by_category(Y,P,sessions),
                fixed_train_mean=summarize(Y,np.full_like(Y,meta['train_mean_m']),sessions),
                still=summarize(Y,np.zeros_like(Y),sessions))
    write('test.json',result)
    print(dataset.rounded(dataset.metrics(Y,P)))
    print(dataset.rounded(result['context']))
    print('See test.json for session, placement, speed and baseline metrics.')

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--freeze',action='store_true')
    if args.parse_args().freeze:freeze()
    else:evaluate()
