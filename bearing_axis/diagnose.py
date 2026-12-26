"""Post hoc paired horizontal errors on development walks only."""
from collections import Counter
import numpy as np
from . import connected as c
from .walks import HERE, process, motion, read_validation, map_vectors, review, run, require

def offsets(pred,label):
    t,p=pred
    index=c.dev.previous(t,label.time)
    valid=(index>=0)&(label.time-t[index]<.25+1.e-9)
    err=p[index]-label.points
    err[~valid]=np.nan
    return err

def classify(label,i,err):
    if not np.isfinite(err).all():
        return 'missing'
    if i==0 or not label.use[i-1]:
        return 'unclear'
    dx,dz=label.points[i]-label.points[i-1]
    if np.hypot(dx,dz)<.5:
        return 'unclear'
    along=dx*err[0]+dz*err[1]
    side=dx*err[1]-dz*err[0]
    return 'cross' if abs(side)>abs(along) else 'ahead' if along>0 else 'behind'

def tabulate(samples):
    summary={}
    for d in [3,5]:
        table=Counter(dict(both=0,gain=0,loss=0,neither=0))
        methods=[]
        for k in range(2):
            failed=Counter(dict(missing=0,unclear=0,cross=0,ahead=0,behind=0))
            bins=[dict(marks=0,fail=0) for _ in range(3)]
            walks=0
            for v,truth,pair in samples:
                any_fail=False
                for i in np.flatnonzero(truth.use):
                    error=pair[k][i]
                    valid=np.linalg.norm(error)<=d
                    if k==0:
                        other=np.linalg.norm(pair[1][i])<=d
                        table['both' if valid and other else 'loss' if valid else 'gain' if other else 'neither']+=1
                    group=bins[int(truth.time[i]>=30.)+int(truth.time[i]>=60.)]
                    group['marks']+=1
                    if not valid:
                        group['fail']+=1
                        any_fail=True
                        failed[classify(truth,i,error)]+=1
                # Count walks once, even when many consecutive references failed.
                walks+=int(any_fail)
            methods.append(dict(errors=dict(failed),walks=walks,seconds=bins))
        summary[str(d)]=dict(joint=dict(table),original=methods[0],adjusted=methods[1])
    return summary

def main():
    previous=review.read(HERE/'connected.json')
    choice=previous['choice']
    rig=review.read(HERE/'freeze.json')
    require(review.stamp(HERE/'bias.mjs')==rig['version']['bias.mjs'],'Different filter')
    model=c.freeze.train_one()
    require(c.freeze.digest(model)==rig['full'],'Different speed model')
    walks=read_validation()
    output,key=process(map_vectors(2),[motion(v,model) for _,v,y in walks])
    require(key==review.read(HERE/'walks.json')['validation']['source'],'Raw motion changed')
    with c.ZipFile(c.ROOT/'Floor Plans.zip') as z:
        graph=c.display.Paths(c.beam.Network(c.json.loads(z.read('Floor Plans/FF_p2.json')),c.SCALE[2]))
    def locate(v):
        return next(pred for code,pred,count in c.follow.variants(graph,v,model) if code==choice)
    samples=[]
    for i,((_,v,truth),variants) in enumerate(zip(walks,output['results'],strict=True)):
        t,x,h,ok,origin=v
        p=np.asarray([r if r is not None else [np.nan]*5 for r in variants[0]])
        turn=np.arctan2(p[:,0]*p[:,3]-p[:,1]*p[:,2],p[:,0]*p[:,2]+p[:,1]*p[:,3])
        new=(t,x,h+np.where(ok,turn,0.),ok,origin)
        old_pos=locate(v)
        new_pos=locate(new)
        samples.append((i,truth,(offsets(old_pos,truth),offsets(new_pos,truth))))
        if (i+1)%20==0:print(i+1,flush=True)
    result=tabulate(samples)
    for k,r in result.items():
        for name,change in [('original','loss'),('adjusted','gain')]:
            old=previous[name]
            require(sum(r['joint'].values())==old['marks']==1034,'Points')
            require(old['hit'+k]==r['joint']['both']+r['joint'][change],'Prior counts')
            require(sum(r[name]['errors'].values())==old['marks']-old['hit'+k],'Error count')
    record=dict(plan=review.stamp(HERE/'DIAGNOSIS.md'),script=review.stamp(HERE/'diagnose.py'),
              input=review.stamp(HERE/'connected.json'),reusedDevelopment=True,postHoc=True,counts=result)
    print(record['counts'])
    run.save(HERE/'diagnosis.json',record)

if __name__=='__main__':main()
