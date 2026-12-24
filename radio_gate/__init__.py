"""Estimate whether a causal magnetic correction is worth taking."""
from pathlib import Path
import json
from pressure_pair import SITES,check,digest,LOCAL as OLD

HERE=Path(__file__).resolve().parent
LOCAL=OLD.parent/'radio-gate-ooftime-v1'
KINDS=('phone','research')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,result):
    path=HERE/(name+'.json')
    if path.exists():
        check(read(name)==result,'Report changed '+name)
        return
    with path.open('x',encoding='utf8',newline='\n') as out:
        json.dump(result,out,allow_nan=False,indent=2)
        out.write('\n')


def stamp(names):
    return {key:digest(HERE/key) for key in names.split()}
