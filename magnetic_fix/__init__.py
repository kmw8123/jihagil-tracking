"""Out-of-session magnetic fixes learned without an incumbent position."""
import json
from path_align import HERE as OLD,LOCAL as DATA,KINDS,SITES,MODES,digest,check

HERE=OLD.parent/'magnetic_fix'
LOCAL=DATA.parent/'magnetic-fix-v1'
CUTS=(.6,.7,.8,.85,.9,.95,.98,1.01)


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
