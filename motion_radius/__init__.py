"""Learn site-specific 5m support from trajectories, not from evaluation point lists."""
from pathlib import Path
import os
import json
from uah_trial.verify import digest

HERE=Path(__file__).resolve().parent
LOCAL=Path(os.environ.get('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'motion_radius_v1'
MODES=('research','phone')
SITES=('2018','2019','2020','2022','2025')
VIEWS=('prior','guarded','strong','raw')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,obj):
    with (HERE/(name+'.json')).open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def source(names):
    return {key:digest(HERE/key) for key in names.split()}
