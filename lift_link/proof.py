"""Bind transfer checks to the current code, numeric model and station coordinate versions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
NAMES = ('PLAN.md', 'detector.mjs', 'bridge.mjs','catalog.mjs','activity.mjs','activity.py',
         'long_replay.py','replay.mjs','proof.py','bridge.test.mjs',
         '../station_system/tracking.mjs','../station_system/gangnam.mjs',
         '../station_system/source.mjs','../station_system/inventory.mjs',
         '../carry_pressure/portable.json','../carry_pressure/portable.mjs',
         '../carry_pressure/export.py','../temporal_vote/time.json',
         'confirmed.json','replay.json','activity.json','long.json','full.json')


def load(name):
    return json.loads((ROOT/name).read_text('utf8'))


def build():
    table = load('../station_system/coverage.json')['stations']
    r = load('confirmed.json')
    assert set(r['stations'])==set(table) and all(not row['fieldVerified'] for row in table.values())
    source = {name: sha256((ROOT/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for name in NAMES}
    key = json.dumps({k:v['registration'] for k,v in table.items()},sort_keys=True, separators=(',',':'))
    return {'source':source, 'registration':sha256(key.encode()).hexdigest(),
            'weights':load('../carry_pressure/portable.json')['package']['sha256'],
            'field_walks':0}


if __name__=='__main__':
    if '--write' in sys.argv:
        with (ROOT/'proof.json').open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(build(),indent=2)+'\n')
    assert build()==load('proof.json')
    print('Matched current model, code and station versions.')
