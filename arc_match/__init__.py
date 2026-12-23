"""Distance-aligned directed trace retrieval on training walks only."""
import json
from pathlib import Path
from pressure_pair import check,digest,SITES
HERE=Path(__file__).resolve().parent
MODES=('research','phone','external')


def stamp(keys):
    return {k:digest(HERE/k) for k in keys.split()}


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def save(key,report):
    with (HERE/(key+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
