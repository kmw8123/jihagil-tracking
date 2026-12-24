"""Post-hoc timing and along- vs cross-chord diagnostics. Never returns a prediction."""
from collections import Counter,defaultdict
import numpy as np
from tracking.filter import xy
from route_transfer import evaluate as ev
from . import joint,cache,read,check,save,stamp


def version():
    return stamp('attribution.py combined-scores.json joint.py cache.py ../tracking/evaluate.py '
                 '../route_transfer/evaluate.py ../route_transfer/site17.py ../tracking/filter.py')


def partitions(t,b,y,origin,gyro):
    e=ev.evaluate(t,b,y,origin)
    actual=xy(y,origin)
    z=actual[:,0]+1j*actual[:,1]
    diff=np.diff(z)
    f=y[1:,3]
    i=t.searchsorted(y[1:,0],side='right')-1
    check((i>=0).all() and np.all(y[1:,0]-t[i]<=.501),'Unexpected last observation')
    q=b[:,0]+1j*b[:,1]
    error=q[i]-z[1:]
    active=np.isfinite(e[:,0])
    wrong=active&(e[:,1]==0)
    hit=(e[:,0]<=5.)&(e[:,1]==1)
    fail=active&~wrong&~hit
    axis=error*diff.conj()/abs(diff).clip(.01)
    known=fail&(e[:,2]==0)&(abs(diff)>=2.)
    lateral=known&(abs(axis.imag)>abs(axis.real))
    ahead=known&~lateral&(axis.real>0.)
    behind=known&~lateral&~ahead
    # Ineligible ticks, floor boundaries and gaps cannot supply apparent recovery.
    # Do not look beyond either adjacent reference; this is never a look-ahead input.
    def near(sign):
        mask=fail.copy()
        found=np.zeros_like(mask)
        limit=np.r_[i[1:]-1,len(t)-1] if sign>0 else np.r_[0,i[:-1]+1]
        for k in range(1,11):
            j=i+k*sign
            mask&=sign*(limit-j)>=0
            j=j.clip(0,len(t)-1)
            mask&=(b[j,2]==f)&np.isfinite(q[j])&(abs(t[j]-t[i])<=5.001)
            found|=mask&(abs(q[j]-z[1:])<=5.)
        return found
    before,after=near(-1),near(1)
    c=abs(diff)
    earlier=np.r_[False,fail[:-1]]&(e[:,2]==0)
    values=dict(points=np.ones(len(f),bool),missing=~active,wrong_floor=wrong,pass5=hit,
            pass3=hit&(e[:,0]<=3.),xy=fail,over10=fail&(e[:,0]>10.),
            along_ahead=ahead,along_behind=behind,lateral=lateral,axis_unclear=fail&~known,
            visited_before=before&~after,visited_after=after&~before,visited_both=before&after,
            outside=fail&~before&~after,successive=fail&earlier)
    groups={'all':values['points'],'gyro' if gyro else 'no_gyro':values['points'],
            'transition':e[:,2]==1,'same':e[:,2]==0,'over5':c>5.,'near':c<=5.,
            'prior_xy':earlier,'rest':~earlier}
    return {name:Counter({k:int((m&v).sum()) for k,v in values.items()}) for name,m in groups.items()}


def main():
    src=version()
    totals=defaultdict(Counter)
    for (s,i,a),(site,j,d) in zip(joint.sealed('combined'),cache.rows(),strict=True):
        check((s,i)==(site,j),'Order')
        np.testing.assert_array_equal(a['t'],d['t'])
        y=ev.truth(s,i)
        g=partitions(a['t'],a['residual'],y,a['origin'],bool(d['gyro']))
        for k,r in g.items():
            totals[k].update(r)
        totals[s].update(g['all'])
    check(src==version() and totals['all']['pass5']==493 and totals['all']['xy']==92,'Closure')
    save('attribution',dict(source=src,groups=totals))
    print(dict(totals['all']))
    print([(k,r['points'],r['pass5'],r['xy'],r['over10']) for k,r in totals.items()])


if __name__=='__main__':
    main()
