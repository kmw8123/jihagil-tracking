"""Distance errors on complete nonoverlapping windows. No test participants."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from graph_walker.pace import speed
from graph_walker.freeze import digest
from pace_sources.wu import batches
from .model import candidates

HERE=Path(__file__).resolve().parent


def metric(truth,v,sensor,width,valid):
    assert len(truth)==len(v)==len(sensor)==len(valid)
    errors=[]
    skipped=lost=0
    for i in range(0,len(v)-width+1,width):
        k=slice(i,i+width)
        if not valid[k].all() or not np.isfinite(truth[k]).all():
            skipped+=1
            continue
        if not sensor[k].all():
            lost+=1
            continue
        errors.append(float(.25*(v[k]-truth[k]).sum()))
    return errors,skipped,lost


def summary(rows):
    errors=[np.asarray(a) for a,_,_ in rows if len(a)]
    v=np.concatenate(errors) if errors else np.array([])
    count=len(v)
    lost=sum(r[2] for r in rows)
    return dict(walks=len(rows),scored=len(errors),n=count+lost,missing=lost,
        unlabelled=sum(r[1] for r in rows),within3=int(np.sum(abs(v)<=3)),within5=int(np.sum(abs(v)<=5)),
        macroMAE=round(float(np.mean([abs(a).mean() for a in errors])),4) if errors else None,
        signedMean=round(float(v.mean()),4) if count else None,
        absoluteP90=round(float(np.quantile(abs(v),.9)),4) if count else None)


def evaluate(models):
    by={}
    for b in batches("val"):
        for name,model in models.items():
            v=speed((b.t,b.x,None,b.imu_ok,None),model)
            for sec in (5,10,30):
                record=metric(b.y,v,b.imu_ok,4*sec,np.isfinite(b.y))
                for k in ("all",b.carry,b.pace,b.carry+"-"+b.pace):
                    by.setdefault((name,k,sec),[]).append(record)
    stats={}
    for (name,key,sec),values in by.items():
        stats.setdefault(name,{}).setdefault(key,{})[str(sec)]=summary(values)
    return stats


def manifest():
    return {k:sha256((HERE/k).read_text('utf8').encode()).hexdigest() for k in
      ["PLAN.md","check.py","model.py","zone.py","../pace_sources/wu.py",
       "../graph_walker/follow.json","../graph_walker/freeze.json"]}


def store(file,report):
    dest=HERE/file
    if dest.exists():
        assert json.loads(dest.read_text(encoding='utf8'))==report
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,sort_keys=True)
            f.write("\n")


def run():
    models=candidates()
    result=dict(source=manifest(),weights={k:digest(v) for k,v in models.items()},scores=evaluate(models))
    for name,data in result["scores"].items():
        print(name,data['all']['10'])
        assert data['all']['10']['walks']==26
    store("distance.json",result)


if __name__=="__main__":
    run()
