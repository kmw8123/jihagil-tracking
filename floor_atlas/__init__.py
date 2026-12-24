"""Portable, pressure-blind matching of surveys across floors."""
import json
from path_align import HERE as OLD,LOCAL as DATA,KINDS,SITES,MODES,digest,check

HERE=OLD.parent/'floor_atlas'
LOCAL=DATA.parent/'floor-atlas-v2'


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def stamp(names):
    return {key:digest(HERE/key) for key in names.split()}


def save(key,doc):
    path=HERE/(key+'.json')
    if path.exists():
        check(doc==read(key),'Changed report '+key)
        return
    with path.open('x',encoding='utf8',newline='\n') as out:
        json.dump(doc,out,indent=2,allow_nan=False)
        out.write('\n')
