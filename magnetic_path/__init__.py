"""Distance-aligned magnetic survey matching with an optional learned correction."""
from pathlib import Path
import json
from pressure_pair import SITES,check,digest

HERE=Path(__file__).resolve().parent
MODES=('research','phone','external')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def stamp(names):
    return {key:digest(HERE/key) for key in names.split()}


def save(name,item):
    file=HERE/(name+'.json')
    if file.exists():
        check(item==read(name),'Existing result differs '+name)
    else:
        with file.open('x',encoding='utf8',newline='\n') as w:
            json.dump(item,w,indent=2,allow_nan=False)
            w.write('\n')
