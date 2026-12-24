"""Freeze portable joint scores and compare only the permitted development streams."""
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
TRAIN=('__init__.py','export.py','../route_transfer/field.py','../route_transfer/train.py',
       '../route_transfer/training.json')
SOURCE=TRAIN+('joint.json','grid.mjs','check.mjs','parity.py','../route_transfer/infer.py',
              '../route_transfer/site17.py','../route_transfer/inputs.json',
              '../corridor_posterior/inputs.py','../corridor_posterior/inputs.json')


def hashes(names=SOURCE):
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in names}


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE/f'{name}.json').read_text('utf8'))


def save(name,doc):
    data=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    check(len(data)<200000,'Review model size')
    (HERE/f'{name}.json').write_bytes(data.encode('ascii'))
    return len(data)
