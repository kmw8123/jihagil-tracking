"""Post-hoc explanation only. No fitting or selection, fixed 63 development recordings."""
from carry_ipin.evaluate import record
from carry_ipin.experiment import track,COUNTS,HERE,np,json,save,hashes,hashlib
from carry_ipin.model import ARMS


def parts(pred,goal):
    """Euclidean error squared = radial difference squared + angular remainder."""
    a=abs(pred)
    b=abs(goal)
    err2=abs(pred-goal)**2
    radial2=(a-b)**2
    heading2=np.maximum(0.,2.*(a*b-(pred*np.conj(goal)).real))
    np.testing.assert_allclose(err2,radial2+heading2,atol=1.e-8,rtol=1.e-8)
    # Angular remainder grows with both vector lengths even at a fixed angle.
    # Explicitly report angle on non-degenerate displacements as a separate statistic.
    keep=(b>=5.)&(a>=.001)
    angle=abs(np.angle(pred[keep]*np.conj(goal[keep]),deg=True))
    return dict(total_mse=float(err2.mean()),radial_mse=float(radial2.mean()),
                bearing_term_mse=float(heading2.mean()),mean_net_m=float(a.mean()),
                angle_n=int(keep.sum()),mean_angle_deg=float(angle.mean()) if len(angle) else None)


def main():
    lock=json.loads((HERE/'fit.json').read_text(encoding='utf8'))
    prior=json.loads((HERE/'validation.json').read_text(encoding='utf8'))
    if lock['sources']!=hashes() or prior['fit_sha256']!=hashlib.sha256((HERE/'fit.json').read_bytes()).hexdigest():
        raise ValueError('wrong initial experiment')
    rows=[record(track(year,'validation',i),lock['weights']) for year,(_,n) in COUNTS.items()
          for i in range(n)]
    cat=lambda k:np.concatenate([row[k] for row in rows])
    data={}
    for key,p,q in [('cumulative','pred','goal'),('adjacent','delta','dz')]:
        pred,goal=cat(p),cat(q)
        scores={}
        for name,v in zip(ARMS,pred.T):
            expected=prior['pooled'][key]['methods'][name]['mean_m']
            np.testing.assert_allclose(abs(v-goal).mean(),expected,rtol=0,atol=1.e-6)
            scores[name]=parts(v,goal)
        data[key]=dict(n=len(goal),mean_reference_net_m=float(abs(goal).mean()),methods=scores)
    save('explanation.json',data)
    print(data)


if __name__=='__main__':
    main()
