"""Compare heading, length and final positions on identical recorded movements."""
import json
from pathlib import Path
from pressure_pair import digest,check,SITES,LOCAL as CACHE
HERE=Path(__file__).resolve().parent
LOCAL=CACHE.parent/'segment-motion-01'


def stamp(files):
    return {f:digest(HERE/f) for f in files.split()}


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,obj):
    with (HERE/(name+'.json')).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)
        stream.write('\n')
