"""Evidence fields in a pedestrian's displacement frame."""
from pathlib import Path
import json
from radius_trail import SITES,MODES,LOCAL as PREVIOUS,digest,check

HERE=Path(__file__).resolve().parent
LOCAL=PREVIOUS.parent/'moving-grid01'


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,doc):
    with (HERE/(name+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write('\n')


def source(names):
    return {name:digest(HERE/name) for name in names.split()}
