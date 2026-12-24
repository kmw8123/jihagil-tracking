"""Causal learned corrections trained through a rolling display."""
import json
from path_align import HERE as OLD,LOCAL as DATA,KINDS,SITES,MODES,digest,check

HERE=OLD.parent/'display_loss'
LOCAL=DATA.parent/'display-loss-v1'
FACTORS=(0.,.25,.5,.75,1.)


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
