"""Scoring only. Marker chord is not a corridor centreline or a continuous track."""
import numpy as np

def errors(ix,y,pred,late=None):
    if late is None:late=np.zeros(len(y),bool)
    chord=np.diff(y,prepend=0j)
    # Rotating an exact one-metre chord can change its computed norm by a few ULPs.
    good=np.isfinite(chord)&(abs(chord)>=1.-1.e-9)
    direction=chord/np.maximum(.001,abs(chord))
    out={}
    for name,path in pred.items():
        offset=path[ix]-y
        missing=late|~np.isfinite(offset)
        along=(offset*direction.conj()).real
        side=(offset*direction.conj()).imag
        out[name]=np.column_stack((np.where(missing,np.inf,abs(offset)),
            np.where(missing|~good,np.inf,abs(along)),np.where(missing|~good,np.inf,abs(side)),good,missing))
    return out

def combine(rows):
    return {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}
def summary(x):
    radial,axis,cross,defined,missing=x.T
    n=len(x);count=int(defined.sum())
    hit3=int((radial<=3.).sum());hit5=int((radial<=5.).sum())
    along=int((axis<=3.).sum());different=int(((axis<=3.)&(cross>5.)).sum())
    def avg(err):
        vals=err[np.isfinite(err)]
        return float(vals.mean()) if len(vals) else None
    return dict(n=n,axis_known=count,missing=int(missing.sum()),axis_hits=along,
        axis_pct=100.*along/n,axis_defined_pct=100.*along/count if count else None,
        side_over5_at_axis_hit=different,horizontal3=hit3,horizontal5=hit5,
        h3_pct=100.*hit3/n,h5_pct=100.*hit5/n,mean_m=avg(radial),axis_mae=avg(axis),
        utility=along/n+.35*hit3/n+.25*hit5/n-.01*float(np.minimum(radial,30).mean()))
def scores(rows):
    result={}
    for name,x in rows.items():
        rec=summary(x)
        b=rows['base']
        for label,j,d in [('axis',1,3.),('h3',0,3.),('h5',0,5.)]:
            old=b[:,j]<=d;now=x[:,j]<=d
            rec[label+'_delta_pp']=100.*(int(now.sum())-int(old.sum()))/len(old)
            rec[label+'_gains']=int((now&~old).sum());rec[label+'_losses']=int((~now&old).sum())
        result[name]=rec
    return result

def summarize(groups):
    by={k:scores(combine(w)) for k,w in groups.items()}
    aggregate=scores(combine([x for g in groups.values() for x in g]))
    utility={m:float(np.mean([v[m]['utility'] for v in by.values()])) for m in aggregate}
    return dict(sites=by,overall=aggregate,criterion=utility)
