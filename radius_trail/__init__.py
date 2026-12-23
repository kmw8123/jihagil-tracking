"""Causal multimodal tracking with spatially distinct peaks from sensor posteriors."""
from pathlib import Path
import json
from motion_radius import LOCAL as PREVIOUS, MODES, SITES
from uah_trial.verify import digest,check

HERE=Path(__file__).resolve().parent
LOCAL=PREVIOUS.parent/'radius_trail01'
K=8


def read(k):
    return json.loads((HERE/(k+'.json')).read_text('utf8'))


def save(k,obj):
    with (HERE/(k+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def source(names):
    return {key:digest(HERE/key) for key in names.split()}
