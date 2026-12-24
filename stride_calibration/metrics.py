"""Optical reference diagnostics. Nothing here runs inside the sensor predictor."""
import numpy as np
from .fit import METHODS,LIMIT,require

WIDTHS = (1,2,6,10)


def rounded(v):
    return round(float(v),6)


def launch(d,ok,axis):
    """One known starting course for the optional vector comparison only."""
    for j in range(2,len(d)-1,2):
        v = d[j]+d[j+1]
        a = axis[j]+axis[j+1]
        if ok[j:j+2].all() and abs(v)>=.5 and abs(a)>1.e-8:
            return j+2,(v/abs(v))*(a/abs(a)).conjugate()
    return None,None


def diagnostics(d,axis,s):
    """Each row is a nonoverlapping window of one length, with its own start."""
    require(d.ndim==2 and d.shape==axis.shape==s.shape and np.isfinite(d).all()
            and np.isfinite(s).all() and (s>=0.).all()
            and np.allclose(abs(axis),1.,rtol=0.,atol=1.e-8),'Bad distance window')
    y = abs(d)
    actual = abs(d.sum(1))
    net = abs((s*axis).sum(1))
    distance_error = s.sum(1)-y.sum(1)
    true_cancel = y.sum(1)-actual
    pred_cancel = s.sum(1)-net
    err = net-actual
    np.testing.assert_allclose(err,distance_error-(pred_cancel-true_cancel),atol=1.e-9,rtol=0.)
    # Actual zero displacement supplies no direction. Keep the estimated axis there.
    truth_heading = np.divide(d,y,out=axis.astype(complex),where=y>1.e-10)
    perfect_axis = abs((s*truth_heading).sum(1))
    perfect_length = abs((y*axis).sum(1))
    return dict(actual=actual,estimate=net,err=err,length_bias=distance_error,
                true_cancel=true_cancel,est_cancel=pred_cancel,
                true_direction_error=abs(perfect_axis-actual),
                true_distance_error=abs(perfect_length-actual))


def indices(ok,first,width):
    require(width in WIDTHS and ok.dtype==bool and ok.ndim==1,'Invalid interval')
    if first is None:
        return np.empty((0,width),int),0
    k = (len(ok)-first)//width
    j = first+np.arange(k*width).reshape(-1,width)
    return j[ok[j].all(1)],k


def record(xy,ok,axis,values):
    n = len(ok)
    require(xy.shape==(n+1,2) and axis.shape==(n,) and tuple(values)==METHODS
            and all(s.shape==(n,) and ((s>=0)&(s<=LIMIT)).all() for s in values.values()),
            'Input lengths')
    d = np.diff(xy[:,0]+1j*xy[:,1])
    start,phase = launch(d,ok,axis)
    out = {}
    for width in WIDTHS:
        j,total = indices(ok,0,width)
        b,vtotal = indices(ok,start,width)
        arms = {}
        for name,s in values.items():
            diag = diagnostics(d[j],axis[j],s[j])
            z = d[b].sum(1)
            p = (axis[b]*s[b]).sum(1)
            if start is not None:
                p *= phase
            vec = abs(p-z)
            size_term = (abs(p)-abs(z))**2
            angle_term = 2*(abs(p)*abs(z)-(p*z.conj()).real)
            np.testing.assert_allclose(vec**2,size_term+angle_term,rtol=0.,atol=1.e-9)
            arms[name] = dict(diag,vector=vec,size_term=size_term,angle_term=angle_term)
        out[str(width)] = dict(total=total,vector_total=vtotal,arms=arms)
    return dict(launch=start is not None,excluded_prefix=n if start is None else start,windows=out)


def summary(rows):
    result = dict(records=len(rows),with_launch=sum(int(r['launch']) for r in rows),
                  vector_prefix_ticks=sum(r['excluded_prefix'] for r in rows),windows={})
    for k in map(str,WIDTHS):
        group = [r['windows'][k] for r in rows]
        total = sum(r['total'] for r in group)
        vt = sum(r['vector_total'] for r in group)
        arms = {}
        for name in METHODS:
            data = {key:np.concatenate([r['arms'][name][key] for r in group])
                    for key in group[0]['arms'][name]}
            e,v = data['err'],data['vector']
            avg = lambda key: rounded(data[key].mean())
            require(len(e)>0,'No eligible optical windows')
            arms[name] = dict(estimate_m=avg('estimate'),bias_m=avg('err'),mae_m=rounded(abs(e).mean()),
                p90_m=rounded(np.quantile(abs(e),.9)),distance_sum_bias_m=avg('length_bias'),
                cancellation_bias_m=rounded((data['est_cancel']-data['true_cancel']).mean()),
                mae_true_axis_m=avg('true_direction_error'),mae_true_distance_m=avg('true_distance_error'),
                vector_mae_m=avg('vector') if len(v) else None,
                vector_size_mse=avg('size_term') if len(v) else None,
                vector_angle_mse=avg('angle_term') if len(v) else None)
        result['windows'][k] = dict(n=len(e),excluded=total-len(e),vector_n=len(v),vector_excluded=vt-len(v),
                                    true_net_m=avg('actual'),true_cancel_m=avg('true_cancel'),models=arms)
    return result


def macro(groups):
    """Weight each dataset × condition once. No pooling across overlapping durations."""
    out = {}
    for key in map(str,WIDTHS):
        windows = [g['windows'][key] for modes in groups.values() for g in modes.values()]
        scores = {}
        for metric in ('mae_m','vector_mae_m'):
            rows = [w for w in windows if w['models']['ipin'][metric] is not None]
            if not rows:
                continue
            x = np.array([[w['models'][k][metric] for k in METHODS] for w in rows])
            scores[metric] = dict(conditions=len(x),mean={k:rounded(v) for k,v in zip(METHODS,x.mean(0))},
                                  improved=int((x[:,-1]<x[:,0]).sum()),worse=int((x[:,-1]>x[:,0]).sum()))
        out[key] = scores
    return out
