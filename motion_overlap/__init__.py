"""Offline time-shifted IMU overlap audit. Results are aggregate only."""
from pathlib import Path
from hashlib import sha256
import json

HERE=Path(__file__).resolve().parent


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def digest(path):
    return sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def publish(key,doc):
    path=HERE/(key+'.json')
    require('source' in doc,'Source fingerprints required')
    if path.exists():
        require(doc==read(key),'Results differ from saved audit')
    else:
        with path.open('x',encoding='utf8',newline='\n') as out:
            json.dump(doc,out,indent=2,allow_nan=False)
            out.write('\n')
