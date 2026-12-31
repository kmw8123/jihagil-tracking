"""Shared CLI plumbing. Keep BLAS single-threaded even with process-level parallelism."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tomllib

ROOT=Path(__file__).resolve().parent
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"


def run(*args):
    print("+ python", *args, flush=True)
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    subprocess.run([sys.executable,"-B","-X","utf8",*args],check=True,env=env,cwd=ROOT)


def config(path):
    with path.open("rb") as f:
        doc=tomllib.load(f)
    if set(doc)!={"version","tracker"} or doc["version"]!="stations-v1":
        raise ValueError("Use a stations-v1 config")
    return doc["tracker"]


def read(folder):
    return json.loads((folder/"result.json").read_text(encoding="utf8"))


def save(folder,record):
    (folder/"result.json").write_text(json.dumps(record,ensure_ascii=False,indent=2,
                                                 allow_nan=False)+"\n",encoding="utf8")


def paired(r):
    before,after=r['before'],r['after']
    if any(before[k]!=after[k] for k in ('ticks','walks','known')):
        raise ValueError('Mismatched denominators')
    gain,loss=after['gains'],after['losses']
    if gain-loss!=after['hit']-before['hit']:
        raise ValueError('Mismatched matched pairs')
    return dict(n=after['ticks'],baseline=before['hit'],current=after['hit'],
                pct=after['hit_pct'],delta_pp=round((gain-loss)*100/after['ticks'],6),
                gains=gain,losses=loss)
