"""Additional floor classifier. Existing MLP weights are never modified."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .train import examples, validation, evaluate, data, SITE, YEAR
from .model import infer, score

def main():
    x,y,levels = examples()
    keep = np.array([i for i in range(x.shape[1]) if i%88 not in (4,47,86)])
    scale = StandardScaler().fit(x[:,keep])
    model = LogisticRegression(C=.1,max_iter=300)
    model.fit(scale.transform(x[:,keep]),y)
    assert list(model.classes_) == [-1,0,1]
    # Retain the original inference API. Zero columns explicitly mask signed features.
    mean, sd = np.zeros(x.shape[1]), np.ones(x.shape[1])
    coef = np.zeros((x.shape[1],3))
    # Expand the existing +/-5 standard deviation clip to +/-50 for this linear model.
    mean[keep] = scale.mean_
    sd[keep] = scale.scale_ * 10.
    coef[keep] = model.coef_.T * 10.
    weights = dict(mean=mean.tolist(),scale=sd.tolist(),coef=[coef.tolist()],
                   bias=[model.intercept_.tolist()])
    val=validation(weights)
    candidates=[]
    for threshold in (.25,.4,.5,.65,.75,.85,.95):
        for duration in (10,14,18,22,26):
            for gap in (2,6):
                params=dict(threshold=threshold,duration=duration,gap=gap)
                results=evaluate(val,levels,params)
                candidates.append((results["all"]["correct"],params,results))
    _,decision,best=max(candidates,key=lambda r:r[0])
    weights["decision"]=decision
    print(YEAR,decision,best,flush=True)
    metrics=dict(year=YEAR,train_rows=len(y),validation_recordings=len(val),
                 missing_pressure_recordings=sum(int(a[3]) for a in val),
                 levels=levels.tolist(), always_start=evaluate(val,levels),
                 validation=best,decision=decision,validation_candidates=len(candidates))
    out=SITE/"floors_reproduction"
    out.mkdir(parents=True,exist_ok=True)
    for name,a in [("linear",weights),("linear_metrics",metrics)]:
        (out/f"{name}_{YEAR}.json").write_text(json.dumps(a,indent=2 if name=="linear_metrics" else None,allow_nan=False)+"\n",encoding="utf8",newline="\n")

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
