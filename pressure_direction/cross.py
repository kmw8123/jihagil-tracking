"""Nested inside the research training pool. Development, not held-out field testing."""
from collections import Counter
from hashlib import sha256
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from .train import make_data, ROOT, write

def block(x, mode):
    z = x.copy()
    for sl, enabled in ((slice(None,16),mode!="imu"),(slice(16,None),mode!="pressure")):
        if not enabled:
            z[:,sl] = np.nan
        else:
            z[~np.isfinite(z[:,sl]).all(axis=1), sl] = np.nan
    return z


def build(rows, hold, mode):
    xx, yy, group = [], [], []
    people = set()
    for i, (pid, fold, carry, kind, sign, n, ds) in enumerate(rows):
        if fold == hold:
            continue
        people.add(pid)
        ticks, x = ds["joint4"]
        assert x.shape[1] == 26
        x = block(x[ticks % 2 == 0],mode)
        x = x[np.isfinite(x).any(axis=1)]
        if mode == "fused":
            complete = x[np.isfinite(x).all(axis=1)]
            x = np.vstack([x, block(complete,"imu"),block(complete,"pressure")])
        if len(x):
            xx.append(x)
            yy.extend([sign]*len(x))
            group.extend([(pid,sign)]*len(x))
    assert not people.intersection(r[0] for r in rows if r[1]==hold)
    counts = Counter(group)
    byclass = Counter(sign for pid,sign in counts)
    w = np.array([1/(counts[k]*byclass[k[1]]) for k in group])
    w *= len(w)/w.sum()
    model = HistGradientBoostingClassifier(max_depth=4, max_leaf_nodes=15,
              max_iter=90, learning_rate=.08, l2_regularization=2, min_samples_leaf=25,
              random_state=20261225, early_stopping=False)
    model.fit(np.vstack(xx),np.array(yy),sample_weight=w)
    assert model.classes_.tolist()==[-1,0,1]
    return model,len(w)


def probability(rows, indices, model, mode):
    if mode=="threshold":
        result=[]
        for i in indices:
            ticks,x=rows[i][-1]["bar2"]
            out=np.full((len(x),3),np.nan)
            keep=np.isfinite(x).all(axis=1)
            z,one=x[keep,0],x[keep,1]
            d=np.where((np.abs(z)>=.5)&(np.sign(z)*one>=.12),np.sign(z),0)
            out[keep]=np.eye(3)[1+d.astype(int)]
            result.append((ticks,out))
        return result
    part=[rows[i][-1]["joint4"] for i in indices]
    x=block(np.vstack([a for _,a in part]),mode)
    valid=np.isfinite(x).any(axis=1)
    prob=np.full((len(x),3),np.nan)
    prob[valid]=model.predict_proba(x[valid])
    return list(zip([k for k,_ in part],np.split(prob,np.cumsum([len(k) for k,_ in part])[:-1])))


def decide(prob, j, length):
    if j<0 or j>=len(prob) or not np.isfinite(prob[j]).all():
        return 3
    w=prob[max(0,j-length+1):j+1]
    missing=np.flatnonzero(~np.isfinite(w).all(axis=1))
    if len(missing):
        w=w[missing[-1]+1:]
    return int(w.mean(axis=0).argmax())-1


def score(result, keys, label, y, d):
    for k in keys:
        c=result.setdefault(k,{}).setdefault(label,Counter())
        c["n"]+=1
        c["ok" if d==y else "missing" if d==3 else "false_vertical" if y==0
          else "reverse" if d==-y else "flat"]+=1


def main():
    rows=list(make_data())
    assert len(rows)==1340
    report={"splits":{},"results":{},"source":{}}
    for path in ["cross.py","CROSS.md","source.py","train.py"]:
        report["source"][path]=sha256((ROOT/path).read_text(encoding="utf8").encode()).hexdigest()
    all_indices=set()
    for hold in range(1,6):
        indices=[i for i,r in enumerate(rows) if r[1]==hold]
        assert not all_indices.intersection(indices)
        all_indices.update(indices)
        info=report["splits"][str(hold)]={"people":len({rows[i][0] for i in indices}),"episodes":len(indices)}
        print(hold,info,flush=True)
        for mode in ("threshold","pressure","imu","fused"):
            model,info[mode]=(None,0) if mode=="threshold" else build(rows,hold,mode)
            outputs=probability(rows,indices,model,mode)
            dest=report["results"].setdefault(mode,{})
            for i,(ticks,p) in zip(indices,outputs,strict=True):
                _,_,carry,kind,y,n,ds=rows[i]
                has=np.isfinite(ds["bar4"][1]).all(axis=1).any()
                cat="vertical" if y else "level"
                keys=["all",cat,kind,"fold"+str(hold),"carry_"+carry,
                      cat+("_has_p" if has else "_no_p"),"fold"+str(hold)+"_"+cat]
                for name,t in (("5s",10),("last",n)):
                    j=t-int(ticks[0]) if len(ticks) else -1
                    for w in (1,16):
                        d=decide(p,j,w)
                        score(dest,keys,name+("_now" if w==1 else "_recent"),y,d)
    assert len(all_indices)==len(rows)
    for k,r in report["results"].items():
        print(k,r["all"]["last_recent"],r["vertical_no_p"]["last_recent"],flush=True)
    print(write(ROOT/"cross.json",report))


if __name__=="__main__":
    main()
