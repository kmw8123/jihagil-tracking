"""Input scope, snapshots and historical control checks."""
from pathlib import Path
import json
import numpy as np
from field_turn import evaluate, predict
from track_pool.score import ctl,fit,verified,verified_matches,MODES
from stride_field.records import ROOT,hashfile,manifest,get,YEARS,N,train_fixes,pm

HERE=Path(__file__).resolve().parent
OUT=ROOT/'correction-value'


def read(key):
    return json.loads((OUT/(key+'.json')).read_text('utf8'))


def save(key,obj):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(key+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False),'utf8')


def version(*names):
    return {k:hashfile(HERE/(k+'.py')) for k in ('storage',*names)}


def previous():
    return json.loads((HERE.parent/'field_turn'/'metrics.json').read_text('utf8'))


def inputs():
    meta=evaluate.read('evaluation')
    if meta['source']!=evaluate.signature() or len(meta['files'])!=252:
        raise ValueError('Wrong control')
    return dict(views=meta['files'],w=ctl.load_control(),original=ctl.setup()[1],
                relative=verified_matches()[0],records=manifest())


def base(job,mode,sig):
    views=verified(evaluate.path(job,mode),sig['views'])
    w=verified(ctl.path(job,mode),sig['w'])
    return dict(screen=views['baseline'],active=w['active'],take=w['take'],level=w['level'],fix=w['fix'])


def sensors(job,sig):
    return dict(original=ctl.prediction(job,sig['original']),relative=verified(fit.path(job),sig['relative']))
