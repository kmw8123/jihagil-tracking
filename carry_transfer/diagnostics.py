"""Decompose horizontal errors for frozen models. No new model selection."""
import json
import numpy as np
try:
    from . import positions as pos
except ImportError:
    import positions as pos
tr=pos.tr
HERE=pos.HERE

def decompose(offset):
    saved=json.loads((HERE/'positions.json').read_text(encoding='utf8'))
    key='adjusted_300ms' if offset else 'provided_timestamps'
    coeff=json.loads((HERE/'results.json').read_text(encoding='utf8'))[key]['coefficients']
    names=[saved['selected'],saved['selected_learned']]
    model=tr.CarryDistance().model
    rows={m:[] for m in names}
    for seq in tr.METRO:
        a,g=tr.read(seq,['acc','gyro'])
        ends=np.arange(pos.START+1,int(min(a[-1,0],g[-1,0]))+1,dtype=float)
        paths=pos.traces(a,g,ends,model,coeff)
        # References below are used only in diagnostics, never during prediction.
        gt,=tr.read(seq,['gt'])
        gt[:,0]-=offset
        ref=pos.prev(gt,np.r_[pos.START,ends])
        yaw=pos.heading(ref[:1])[0]
        target=pos.horizontal(ref)
        d=target[1:]-target[0]
        v=np.diff(target)
        for name in names:
            pred=yaw*paths[name]
            estimated=np.diff(np.r_[0.,pred])
            err=np.abs(pred-d)
            radius_diff=np.abs(np.abs(pred)-np.abs(d))
            tangent=np.sqrt(np.maximum(0.,err**2-radius_diff**2))
            moving=abs(v)>=.80
            has_heading=moving&(abs(estimated)>=.05)
            angle=np.degrees(np.abs(np.angle(estimated*v.conjugate())))
            rows[name].append(np.c_[err,radius_diff,tangent,angle,moving,has_heading])
    out={}
    for name in names:
        e,r,h,theta,moving,ok=np.concatenate(rows[name]).T
        assert sum(e<=5)==saved[key]['metro'][name]['success5']
        assert np.allclose(e**2,r**2+h**2)
        theta=theta[ok>0]
        out[name]=dict(n=len(e),actual_success=np.sum(e<=5),missed=np.sum(e>5),
            misses_with_radial_error_over_5m=np.sum(r>5),
            misses_with_radial_error_within_5m=np.sum((r<=5)&(e>5)),
            radial_error_median=np.median(r),angular_component_median_m=np.median(h),
            moving_seconds=np.sum(moving),heading_available=len(theta),
            heading_error_median_deg=np.median(theta),heading_error_p90_deg=np.percentile(theta,90))
    return out

if __name__=='__main__':
    selected=json.loads((HERE/'position_selection.json').read_text(encoding='utf8'))
    assert pos.hashes()==selected['hashes']
    r={'adjusted_300ms':decompose(tr.OFFSET),'provided_timestamps':decompose(0.)}
    tr.write('diagnostics.json',r)
    print(tr.clean(r['adjusted_300ms']))
