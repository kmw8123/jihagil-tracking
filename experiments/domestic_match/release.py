"""Confirm the bundled parameters against the original fixed split. No per-walk output."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from .cohort import read, folds, fit
from .model import load, export, WEIGHTS
from .run import trial, combine
from .tracker import DEFAULT


def check(manifest, root):
    raw, x, fixes, maps, plans = read(manifest,root)
    _, train, val, test, _ = next(folds(raw))
    original = fit(raw,x,train,val,test)
    with TemporaryDirectory() as directory:
        p = Path(directory)/"weights.json"
        export(original,p)
        if p.read_text()!=WEIGHTS.read_text():
            raise ValueError("Original training inputs do not match the released coefficients")
    for group in (test, [k for k in test if raw[k]["role"]=="recent"]):
        tables = []
        for model in (original,load()):
            rows = [trial(model,raw[k],x[k],fixes[k],maps[raw[k]["site"]],plans[raw[k]["site"]],7)
                    for k in group]
            tables.append(combine(rows))
        for scope in ("level","all"):
            prev, actual = [t[scope][DEFAULT] for t in tables]
            print(len(group),scope,actual["n"],prev["along3"],actual["along3"],flush=True)
            if prev["along3"]!=actual["along3"]:
                raise ValueError("Bundled parameters changed hit counts")


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
