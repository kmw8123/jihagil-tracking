"""Preflight and post-replay audits. No field recording is stored here."""
from hashlib import sha256
from pathlib import Path

from field_ready import Invalid,check

HERE = Path(__file__).resolve().parent


def source(extra=''):
    files = ('__init__.py __main__.py study.py intervals.py ../field_ready/audit.py '
             '../field_ready/__init__.py ../field_eval/points.py ../field_eval/score.py '
             '../stationmap/adapter.py ../stationmap/projection.py ../recorder/bridge.py '
             '../recorder/recording.py ../tracking/evaluate.py ../tracking/train.py '
             '../tracking/motion.py ../tracking/filter.py ../tracking/attitude.py '
             '../recovery/guard.py ../recovery/service.py ../recovery/refresh.py '
             '../floors/model.py ../floors/linear_2022.json ../models/ipin2025/fit.json ')
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for k in (files+extra).split()}
