"""Paired ablation of barometer observations in existing development walks."""
import json
from pathlib import Path
from walk_graph import LOCAL as PREV,SITES,digest,check
HERE=Path(__file__).resolve().parent
LOCAL=PREV.parent/'pressure-pair-01'


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def stamp(names):
    return {name:digest(HERE/name) for name in names.split()}


def save(name,report):
    with (HERE/(name+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
