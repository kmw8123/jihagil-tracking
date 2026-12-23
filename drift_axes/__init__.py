"""Aggregate-only diagnostic for completed IPIN development forecasts."""
from pathlib import Path
import json
from uah_trial.verify import check,digest

HERE=Path(__file__).resolve().parent
MODES=('research','phone')
SITES=('2018','2019','2020','2022','2025')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def source():
    names="""__init__.py PLAN.md audit.py ../segment_motion/evaluation.py ../segment_motion/prepare.py
    ../segment_motion/streams.json ../segment_motion/cache.py ../segment_motion/input-phone.json
    ../history_rank/metrics.json ../history_rank/evaluate.py ../history_rank/estimator.py
    ../tracking/train.py ../tracking/evaluate.py ../route_transfer/evaluate.py ../recorder_channels/evaluate.py"""
    return {k:digest(HERE/k) for k in names.split()}
