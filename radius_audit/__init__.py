"""Retrospective coverage of frozen, floor-constrained sensor proposals."""
import json
from pathlib import Path
from uah_trial.verify import digest

HERE=Path(__file__).resolve().parent
RANKS=(1,3,8)
TAGS=('single','multi','change','hand_protocol','negative')
SITES=('2018','2019','2020','2022','2025')
MODES=('research','phone')


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def source():
    files=('__init__.py diagnose.py ../radius_trail/__init__.py ../radius_trail/cache.py '
           '../radius_trail/peaks.py ../radius_trail/cache-research.json ../radius_trail/cache-phone.json '
           '../motion_radius/evaluate.py ../motion_radius/predict.py ../motion_radius/results-phone.json '
           '../motion_radius/results-research.json ../tracking/train.py ../tracking/evaluate.py '
           '../route_transfer/evaluate.py ../recorder_channels/evaluate.py')
    return {k:digest(HERE/k) for k in files.split()}
