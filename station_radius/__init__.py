"""Station-local classification of achievable walking radii. NIA AI Hub 71420."""
from pathlib import Path
import json
from uah_trial.verify import digest

HERE=Path(__file__).resolve().parent
SITES=('gangnam','ddp')
PROTOCOLS=('day','space','device')
STEPS=(3,7,14)
SEED=71426


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def hashes(paths):
    return {k:digest(HERE/k) for k in paths.split()}


def save(path,obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
