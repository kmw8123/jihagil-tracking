"""Online re-localization from timestamp-free survey sequences."""
import json
from yaw_anchor import HERE as ROOT,LOCAL as CACHES,digest,check

HERE=ROOT.parent/'deep_relock'
LOCAL=CACHES.parent/'deep-relock-v1'


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def stamp(files):
    return {k:digest(HERE/k) for k in files.split()}


def save(key,d):
    path=HERE/(key+'.json')
    if path.exists():
        check(d==read(key),'Different result '+key)
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(d,f,indent=2,allow_nan=False)
            f.write('\n')
