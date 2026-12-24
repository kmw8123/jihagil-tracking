"""Development-only provenance of no-barometer floor errors."""
import json
from magnetic_fix import HERE as PREV,check,digest
HERE=PREV.parent/'level_source'


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def seal(key,doc):
    dest=HERE/(key+'.json')
    if dest.exists():
        check(doc==read(key),'Changed results')
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')
