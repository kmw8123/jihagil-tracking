"""Private end-to-end receipt-time and standalone inference checks."""
from pathlib import Path
import sys
import numpy as np

from experiments.domestic import engine
from .cohort import read, folds, fit
from .tracker import MODES, DEFAULT, estimate, prepare, replay


def verify(manifest, root):
    raw, x, gps, maps, plans = read(manifest, root)
    tested = total = 0
    for _,train,val,test,primary in folds(raw):
        if not primary:
            continue
        model = fit(raw,x,train,val,test)
        for key in test:
            a = raw[key]
            t, site = a["t"], a["site"]
            args = (maps[site], plans[site], a["origin"])
            start = x[key]["start"]
            def compute(z, pressure, fixes):
                sensor = prepare(model,z,a["ios"],pressure,fixes)
                masses = {k:[] for k in ("pf","hmm")}
                changes = set(sensor.events)
                def audit(tick, name, b):
                    mass = () if b is None else tuple(b.mass())
                    count = b.resamples if b else 0
                    if count==1 and masses[name] and masses[name][-1][0]==0:
                        changes.add(tick)
                    masses[name].append((count,mass))
                return replay(sensor,*args,audit=audit), masses, changes
            full, posterior, changes = compute(x[key],a["baro"],gps[key])
            path = estimate(model,a["acc"],a["gyro"],a["baro"],t,a["ios"],*args,
                            fixes=gps[key],register_at=start)
            np.testing.assert_allclose(path,full[DEFAULT],atol=1e-8,rtol=0)
            cuts = {i+d for i in changes for d in (-1,0,1)}
            cuts.update(np.linspace(12,len(t)-1,7,dtype=int))
            for j in sorted(i for i in cuts if 10<=i<len(t)):
                end = t[j]*1e9
                streams = [a[k][a[k][:,1]<=end] for k in ("acc","gyro","baro")]
                loc = gps[key][gps[key][:,1]<=end]
                z = engine.front(*streams,t[:j+1],start)
                values, history, _ = compute(z,streams[-1],loc)
                for mode in MODES:
                    np.testing.assert_allclose(values[mode],full[mode][:j+1],rtol=0,atol=1e-8,
                                               err_msg=f"{mode} at cutoff {j}")
                for mode in history:
                    for (r,w),(p,v) in zip(history[mode],posterior[mode][:j+1],strict=True):
                        if r!=p:
                            raise ValueError("Resampling changed with unseen data")
                        np.testing.assert_allclose(w,v,rtol=0,atol=1e-8)
                total += 1
            tested += 1
            print(f"{tested} walks, {total} prefixes, {len(MODES)} paths, both posteriors OK", flush=True)


if __name__=="__main__":
    verify(*map(Path,sys.argv[1:]))
