"""Fixed development checks for the constrained mixture. No held-out people."""
from pathlib import Path
from hashlib import sha256
import json
from graph_walker.freeze import digest
from pace_transfer.check import evaluate,manifest,HERE as old
from pace_transfer.model import candidates
from .model import calibrate,Blend

here=Path(__file__).resolve().parent


def save(file,result):
    f=here/file
    if f.exists():
        assert json.loads(f.read_text('utf8'))==result
    else:
        with f.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(result,stream,sort_keys=True,indent=2)
            stream.write("\n")


def distance_ok(base,new):
    score=lambda d,k:d[k]["10"]["macroMAE"]
    return (score(new,"all")<=score(base,"all") and
            score(new,"hand-fast")<score(base,"hand-fast") and
            new["all"]["10"]["missing"]<=base["all"]["10"]["missing"])


def run():
    prev=json.loads((old/"distance.json").read_text('utf8'))
    assert prev["source"]==manifest()
    gate=calibrate()
    models=candidates()
    assert {k:digest(v) for k,v in models.items()}==prev["weights"]
    blend=Blend(models["original"],models["joint"],gate)
    results=evaluate({"joint":models["joint"],"original":models["original"],"blend":blend})
    for k in ("original","joint"):
        assert results[k]==prev["scores"][k]
    ok=distance_ok(results["joint"],results["blend"])
    score={k:{name:v[name]['10']['macroMAE'] for name in ['all','hand-fast','pocket','slow','fast']} for k,v in results.items()}
    save("distance.json",dict(scores=results,summary=score,distancePassed=ok,inputs=prev["weights"],
       gate=digest(gate),sources={f:sha256((here/f).read_text('utf8').encode()).hexdigest()
       for f in ["model.py","check.py","PLAN.md","../pace_transfer/distance.json"]}))
    print(ok,score)


if __name__=="__main__":
    run()
