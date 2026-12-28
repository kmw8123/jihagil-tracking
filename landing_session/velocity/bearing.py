"""One initial bearing, no subsequent yaw, clock, waypoint or origin resets."""
import json
from hashlib import sha256
import numpy as np
from . import fit

def align(observed, known, covered):
    if not covered or abs(observed)<1 or abs(known)<3:return None
    return known/abs(known)*(observed.conjugate()/abs(observed))

def evaluate(y,before,after):
    # Ground truth east and north -> local clockwise x,z. First chord only.
    xy=fit.xy(y,y[0,1:3])
    pos=xy[:,0]-1j*xy[:,1]
    t=y[:,0]
    fit.check(len(pos)>=2 and np.all(np.diff(t)>0),'Need two ordered checkpoints')
    fit.check(len(before)==len(after) and len(before)>0,'Mismatched reports')
    np.testing.assert_array_equal(before[:,2:],after[:,2:])
    idx=np.floor(t*2).astype(int)
    stops=np.clip(idx,0,len(before))
    def history(u):
        return np.r_[0j,np.cumsum(u[:,0]+1j*u[:,1])][stops]
    base=history(before)
    corrected=history(after)
    valid=np.r_[0,np.cumsum(before[:,4])][stops]
    enough=valid[1]-valid[0]>=1.8*(t[1]-t[0])
    angle=align(base[1]-base[0],pos[1]-pos[0],enough)
    output=[]
    for i in range(2,len(t)):
        ok=angle is not None and 1<=idx[i]<=len(before) and bool(before[idx[i]-1,4])
        def errs(v):
            if not ok:return None
            ab=abs((v[i]-v[1])*angle-(pos[i]-pos[1]))
            relative=abs((v[i]-v[i-1])*angle-(pos[i]-pos[i-1]))
            return float(ab),float(relative)
        output.append((bool(y[i,3]!=y[i-1,3]),errs(base),errs(corrected)))
    return angle is not None,output

def score(rows):
    def one(data):
        result=dict(n=len(data),unavailable=sum(v[1] is None for v in data))
        for k,name in enumerate(('prior','candidate'),1):
            available=[t[k] for t in data if t[k] is not None]
            def metrics(component):
                a=np.array([v[component] for v in available])
                return dict(hit3=int(sum(a<=3)),hit5=int(sum(a<=5)),
                    medianM=round(float(np.median(a)),4) if len(a) else None)
            result[name]=dict(continuous=metrics(0),interval=metrics(1))
        for c,n in enumerate(('continuous','interval')):
            v=[r for r in data if r[1] is not None]
            result[n]=dict(lost5=sum(r[1][c]<=5<r[2][c] for r in v),
                gained5=sum(r[2][c]<=5<r[1][c] for r in v))
        return result
    return dict(all=one(rows),change=one([r for r in rows if r[0]]),same=one([r for r in rows if not r[0]]))

def main():
    trained=json.loads((fit.HERE/'fit.json').read_text('utf8'))
    fit.check(trained['model']==sha256(fit.WEIGHTS.read_bytes()).hexdigest() and
              trained['code']==fit.files(),'Model changed')
    source={k:sha256((fit.HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for k in ('BEARING.md','bearing.py')}
    digest=sha256()
    all_rows=[]
    years={}
    with fit.node() as base,fit.node(True) as other:
        for yr,count in fit.VALID.items():
            year=[]
            count_ok=0
            for i in range(count):
                j=yr,'validation',i
                events=fit.raw(j)
                digest.update(events)
                old=base(events)
                new=other(events)
                with np.load(fit.paths(j)[0],allow_pickle=False) as f:y=f['POSI']
                digest.update(y.astype('<f8').tobytes())
                valid,rows=evaluate(y,old,new)
                count_ok+=valid
                fit.check(len(rows)==len(y)-2,'Incomplete')
                year.extend(rows)
            years[yr]=dict(sessions=count,initialized=count_ok,**score(year))
            print(yr,count_ok,years[yr]['all'],flush=True)
            all_rows.extend(year)
    previous=json.loads((fit.HERE/'validation.json').read_text('utf8'))
    fit.check(digest.hexdigest()==previous['source'],'Different validation input')
    out=dict(years=years,pooled=score(all_rows),fieldVerified=False,floorScored=False,
             firstTwoKnown=True,model=trained['model'],source=digest.hexdigest(),code=source)
    print(out['pooled']['all'],flush=True)
    fit.save(fit.HERE/'bearing.json',out)

if __name__=='__main__':main()
