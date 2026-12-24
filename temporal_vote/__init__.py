"""Temporal convolution over grid evidence for relative position decisions."""
import json
from yaw_anchor import HERE as PRIOR,LOCAL as ROOT,check,digest,SITES,MODES

HERE=PRIOR.parent/'temporal_vote'
LOCAL=ROOT.parent/'temporal-vote-v1'
ALL=(*MODES,'external')


def read(k):
    return json.loads((HERE/(k+'.json')).read_text('utf8'))


def stamp(keys):
    return {k:digest(HERE/k) for k in keys.split()}


def save(k,d):
    s=json.dumps(d,allow_nan=False,indent=2)+'\n'
    f=HERE/(k+'.json')
    if f.exists():
        check(d==read(k),'Changed result '+k)
        return
    with f.open('x',encoding='utf8',newline='\n') as g:
        g.write(s)
