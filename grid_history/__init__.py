"""Grid history comparison on the existing development inputs only."""
from hashlib import sha256
from pathlib import Path
import json
from grid_mobile import check,hashes as previous_hashes

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/f'{name}.json').read_text('utf8'))


def hashes():
    prior=previous_hashes()
    check(prior==read('../grid_mobile/parity')['source'],'Candidate stage changed')
    names=('__init__.py','history.mjs','check.mjs','parity.py',
           '../grid_mobile/parity.json','../sequence_match/samples.py',
           '../signal_sequence/history.py','../signal_sequence/early.py')
    return {name:sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for name in names}|{name if name.startswith('../') else '../grid_mobile/'+name:value
                                for name,value in prior.items()}


def save(report):
    text=json.dumps(report,allow_nan=False,sort_keys=True,indent=2)+'\n'
    (HERE/'parity.json').write_bytes(text.encode('ascii'))
