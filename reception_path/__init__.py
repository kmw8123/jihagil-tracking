"""Observation schedules, early localization and delayed radio use."""
import json
from pathlib import Path
from segment_motion import check,digest,SITES,LOCAL as CACHE
HERE=Path(__file__).resolve().parent
LOCAL=CACHE.parent/'reception-path-01'
MODES=('none','sparse','full')


def stamp(files):
    return {f:digest(HERE/f) for f in files.split()}


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,obj):
    with (HERE/(name+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')
