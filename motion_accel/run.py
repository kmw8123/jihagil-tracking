"""Train once and check development runs. The test data have no reader here."""
import os
for env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from graph_walker.freeze import digest
from graph_walker.fetch import ROOT, verify
from pace_sources.wu import check
from .model import train
from .evaluate import ff, wu
from .pilot import inspect

HERE = Path(__file__).resolve().parent
FILES = ("PLAN.md", "run.py", "model.py", "evaluate.py", "pilot.py",
         "../graph_walker/data.py", "../graph_walker/dev.py", "../graph_walker/fetch.py",
         "../graph_walker/pace.py", "../graph_walker/freeze.py",
         "../pace_transfer/model.py", "../pace_transfer/check.py", "../pace_transfer/distance.json",
         "../pace_sources/wu.py", "../pace_sources/fetch_tolife.py", "../pace_sources/tolife.py",
         "../pace_sources/TOLIFE_PLAN.md", "../carry/fetch.py")


def signatures(files):
    return {f: sha256((HERE/f).read_text("utf8").encode()).hexdigest() for f in files}


def save(name, doc):
    path = HERE / name
    if path.exists():
        check(json.loads(path.read_text('utf8')) == doc, 'Changed result or dependencies')
    else:
        with path.open('x', encoding='utf8', newline='\n') as f:
            json.dump(doc, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')


def run():
    for source in ('IMU.zip', 'Ground Truths.zip'):
        verify(ROOT/source)
    model, info = train()
    report = dict(source=signatures(FILES), model=digest(model), training=info,
                  versions=[np.__version__, sklearn.__version__])
    print("Fitted", info, flush=True)
    report["wu"] = wu(model)
    print("WU 10 s", report["wu"]["models"]["accel"]["all"]["10"], flush=True)
    report["graph"] = ff(model)
    print("FF development", report["graph"], flush=True)
    report["pilot"] = inspect(model)
    print("Pilot sensor checks", report["pilot"], flush=True)
    save("development.json", report)


if __name__ == "__main__":
    run()
