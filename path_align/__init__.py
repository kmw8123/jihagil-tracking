"""Sequential alignment of magnetic surveys without a known destination."""
from radio_gate import KINDS,SITES,check,digest,HERE as GATE,LOCAL as INPUT
import json
HERE=GATE.parent/'path_align'
LOCAL=INPUT.parent/'path-align-v1'
MODES=('research','none','sparse','full')


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def stamp(keys):
    return {k:digest(HERE/k) for k in keys.split()}


def save(name,value):
    path=HERE/(name+'.json')
    if path.exists():
        check(read(name)==value,'Changed result '+name)
        return
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,allow_nan=False,indent=2)
        f.write('\n')
