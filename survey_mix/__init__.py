"""Route and session-disjoint training screens, evaluated on common development inputs."""
from pathlib import Path
import json
from pressure_pair import check,digest,SITES,LOCAL as PREV
HERE=Path(__file__).resolve().parent
LOCAL=PREV.parent/'survey-mix-01'


def stamp(keys):
    return {k:digest(HERE/k) for k in keys.split()}


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def save(key,report):
    with (HERE/(key+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
