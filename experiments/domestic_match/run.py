"""Private paired replay. Only publish aggregate rows, never manifests or local files."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import labels
from .cohort import read, folds, fit, level_walk
from .tracker import prepare, replay, MODES, CONTROL


def trial(model, a, x, fixes, station, plans, seed):
    s = prepare(model, x, bool(a["ios"]), a["baro"], fixes)
    active = {mode:np.zeros(len(s.path), bool) for mode in ("pf", "hmm")}

    def audit(t, mode, bank):
        active[mode][t] = bank is not None

    paths = replay(s, station, plans, a["origin"], seed=seed, audit=audit)
    return dict(errors={k:labels.evaluate(a, p, x["start"]) for k,p in paths.items()},
                level=level_walk(a, x["start"]), mapped=(active["pf"] & active["hmm"])[5:],
                changed={k:abs(p[5:]-paths[CONTROL][5:])>1.e-6 for k,p in paths.items()})


def combine(rows):
    out = {}
    for scope in ("level","all"):
        table = out[scope] = {}
        mask = np.concatenate([r["level"] for r in rows])
        if scope=="all":
            mask[:] = True
        if not mask.any():
            continue
        mapped = np.concatenate([r["mapped"] for r in rows])[mask]
        for method in rows[0]["errors"]:
            errors = np.concatenate([r["errors"][method] for r in rows])[mask]
            changed = np.concatenate([r["changed"][method] for r in rows])[mask]
            stats = labels.metrics(errors)
            ok = errors[:,0]<=3.
            if method==CONTROL:
                ref = ok
            stats.update(pct=round(100.*ok.mean(), 5),
                         change_pp=round(100.*(ok.mean()-ref.mean()), 5),
                         gained=int(sum(ok&~ref)), lost=int(sum(ref&~ok)),
                         mapped=int(sum(mapped)), changed=int(sum(changed)))
            table[method] = stats
    return out


def check(actual, expected):
    for scope in ("all","level"):
        if not actual[scope] and not expected[scope]:
            continue
        got, old = actual[scope][CONTROL], expected[scope][CONTROL]
        for key in ("n","along3","radial3","radial5","missing","ahead","behind","mae"):
            if got[key]!=old[key] and (key!="mae" or not np.isclose(got[key],old[key],rtol=0,atol=1.e-9)):
                raise ValueError(f"Control drift in {scope} {key}: {got[key]} v {old[key]}")


def choose(stats):
    # For the separate validation-only policy, pick before reading the test output.
    # Abstain if a metric is unavailable or no change has validation support.
    if not all(stats.values()):
        return CONTROL
    return max((m for m in MODES if all(d[m]["change_pp"]>=0 for d in stats.values())),
               key=lambda m:sum(d[m]["pct"] for d in stats.values()))


def benchmark(manifest, root, output, verify, seeds):
    raw, X, fixes, maps, plans = read(manifest, root, verify)
    old = json.loads((root/"planar/scores.json").read_text(encoding="utf8")) if verify else None
    output.mkdir(exist_ok=True,parents=True)
    trained = {}
    recent = [k for k,a in raw.items() if a["role"]=="recent"]
    for seed in seeds:
        result = dict(seed=seed, groups={}, walks={}, splits={}, validation={}, decisions={})
        cache, rotation = {}, {}
        for tag,train,val,test,primary in folds(raw):
            if verify:
                prev = old["folds"][tag]
                if any(set(prev[n])!=set(v) for n,v in zip(("train","validation","test"),(train,val,test))):
                    raise ValueError("Changed station assignment")
            key = tuple(sorted(train))
            if key not in trained:
                trained[key] = fit(raw,X,train,val,test)
            model = trained[key]
            if tag=="fixed" and seed==seeds[0]:
                model.save(output/"pedestrian.npz")

            def run(k):
                if (key,k) not in cache:
                    a = raw[k]
                    cache[key,k] = trial(model, a, X[k], fixes[k], maps[a["site"]], plans[a["site"]], seed)
                return cache[key,k]

            validation = combine([run(k) for k in val])
            decision = choose(validation)
            result["validation"][tag] = validation
            result["decisions"][tag] = decision
            records = {}
            for k in test:
                r = run(k)
                records[k] = dict(r, **{name:dict(r[name], selected=r[name][decision])
                                        for name in ("errors","changed")})
            if tag=="fixed":
                fixed = records
            else:
                stats = combine(list(records.values()))
                if verify:
                    check(stats,old["splits"][tag])
                result["splits"][tag] = stats
                if primary:
                    if set(rotation).intersection(records):
                        raise ValueError("Duplicate primary test")
                    rotation.update(records)
        if set(rotation)!=set(raw):
            raise ValueError("Missing primary test")
        for name, rows in (("rotation",rotation),("fixed",fixed)):
            for k,r in rows.items():
                label = name+"/"+k
                stats = combine([r])
                if verify:
                    check(stats,old["walks"][label])
                result["walks"][label] = stats
        for name,rows,keys in (("rotation",rotation,sorted(rotation)),("new",fixed,recent),
                                ("fixed",fixed,sorted(fixed)),("rotation_new",rotation,recent)):
            if not keys:
                continue
            stats = combine([rows[k] for k in keys])
            if verify:
                check(stats,old["groups"][name])
            result["groups"][name] = stats
            if name in ("rotation","new"):
                print(seed,name, {m:tuple(d[m]["along3"] for d in stats.values() if d)
                                  for m in stats["all"]},flush=True)
        file = output/f"scores-{seed}.json"
        file.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify",action="store_true",help="Require historical control and map checksums")
    parser.add_argument("--seeds",type=int,nargs="+",default=[7])
    args = parser.parse_args()
    benchmark(args.manifest,args.root,args.output,args.verify,args.seeds)
