"""Use a past position only when subsequent inertial movement remains credible."""
from pathlib import Path
import json
from pressure_pair import SITES,digest,check

HERE=Path(__file__).resolve().parent
MODES=('research','phone','external')


def read(k):
    return json.loads((HERE/(k+'.json')).read_text('utf8'))


def stamp(names):
    return {k:digest(HERE/k) for k in names.split()}


def save(key,record):
    f=HERE/(key+'.json')
    if f.exists():
        check(read(key)==record,'Existing result differs '+key)
        return
    with f.open('x',encoding='utf8',newline='\n') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
