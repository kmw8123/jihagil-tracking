"""Transition learning and streaming pedestrian map matching."""
import json
from pathlib import Path
from moving_grid import LOCAL as PRIOR,SITES,check,digest

HERE=Path(__file__).resolve().parent
LOCAL=PRIOR.parent/'walk-graph-01'
MODES=('phone','research','external')
EXTRA=('CAR','UJITI','UJIUB')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,record):
    with (HERE/(name+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write('\n')


def stamp(names):
    return {n:digest(HERE/n) for n in names.split()}
