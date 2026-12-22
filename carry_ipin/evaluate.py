"""Sparse marker evaluation. No interpolated truth or checkpoint resets."""
from carry_ipin.experiment import COUNTS,track,integrate,save,hashes,HERE,np,hashlib
from carry_ipin.model import ARMS,combine


def record(row,weights):
    out,ok,ref,stop,dt,same,age=row
    steps=combine(out,ok,weights)
    z=integrate(steps,stop)
    return dict(n=len(out),used=int(ok.sum()),zero=int((abs(out[:,0])==0).sum()),
                dt=dt,age=age,same=same,delta=np.diff(z,axis=0),elapsed=np.cumsum(dt),
                dz=np.diff(ref),goal=ref[1:]-ref[0],pred=z[1:]-z[:1])


def metrics(pred,goal):
    def one(arm):
        d=abs(arm-goal)
        radial=abs(arm)-abs(goal)
        return dict(mean_m=float(d.mean()),p50_m=float(np.median(d)),p90_m=float(np.percentile(d,90)),
                    hit3=int((d<=3).sum()),hit5=int((d<=5).sum()),
                    radial_mae_m=float(abs(radial).mean()),radial_bias_m=float(radial.mean()))
    return dict(markers=len(goal),methods={k:one(x) for k,x in zip(ARMS,pred.T)}) if len(goal) else dict(markers=0)


def summarize(rows,details=False):
    cat=lambda name:np.concatenate([r[name] for r in rows])
    pred,goal=cat('pred'),cat('goal')
    delta,dz=cat('delta'),cat('dz')
    same5=cat('same')&(abs(dz)>=5)
    n=sum(r['n'] for r in rows)
    summary=dict(records=len(rows),ticks=n,eligible=sum(r['used'] for r in rows),
                 zero=sum(r['zero'] for r in rows),stale=int((cat('age')>.500001).sum()),
                 cumulative=metrics(pred,goal),adjacent=metrics(delta,dz),
                 same5=metrics(delta[same5],dz[same5]))
    if details:
        late=cat('elapsed')>60
        dt=cat('dt')
        near=(dt>=10)&(dt<=30)
        change=~cat('same')
        summary.update(after60=metrics(pred[late],goal[late]),adjacent10_30=metrics(delta[near],dz[near]),
                       adjacent_change=metrics(delta[change],dz[change]))
        # Resample whole recordings as paired clusters. Gaps and tied reference points
        # remain inside their respective cluster. Not a user-level confidence interval.
        errors=[abs(r['pred']-r['goal'][:,None]) for r in rows]
        diff=np.array([(e-e[:,:1]).sum(0) for e in errors])
        count=np.array(list(map(len,errors)))
        rng=np.random.default_rng(20261222)
        idx=rng.integers(len(rows),size=(4000,len(rows)))
        sample=diff[idx].sum(1)/count[idx].sum(1)[:,None]
        summary['paired_vs_baseline']={key:dict(
            delta_m=float(diff[:,i].sum()/count.sum()),
            record_macro_delta_m=float((diff[:,i]/count).mean()),
            records_better=int((diff[:,i]<-1e-6).sum()),
            records_worse=int((diff[:,i]>1e-6).sum()),
            bootstrap_p025_p975_m=np.quantile(sample[:,i],[.025,.975]).tolist())
            for i,key in enumerate(ARMS[1:],1)}
    return summary


def evaluate(weights):
    records=[]
    years={}
    for year,(_,n) in COUNTS.items():
        rows=[record(track(year,'validation',i),weights) for i in range(n)]
        years[year]=summarize(rows)
        print(year,years[year]['eligible'],years[year]['ticks'],flush=True)
        records.extend(rows)
    pooled=summarize(records,True)
    digest=lambda name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    save('validation.json',dict(fit_sha256=digest('fit.json'),evaluation_sha256=digest('evaluate.py'),
                                pooled=pooled,years=years))
    print(pooled['cumulative'])
    print(pooled['paired_vs_baseline'])
