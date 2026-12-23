"""Audit the correction-screen distribution, without fitting any model."""
from pathlib import Path
import json
from uah_trial.verify import check, digest

HERE = Path(__file__).resolve().parent
SITES = ('2018','2019','2020','2022','2025')
MODES = ('phone','research')


def source():
    names = """__init__.py audit.py PLAN.md ../history_rank/survey.py ../history_rank/diagnose.py
    ../history_rank/train.py ../history_rank/fit.json ../history_rank/survey.json
    ../history_rank/metrics.json ../history_rank/estimator.py ../signal_match/motion.py
    ../signal_match/baseline.py ../signal_match/score.py ../signal_sequence/prepare.py
    ../corridor_bank/crossfit.py ../field_timing/proxy.py ../aihub71420/advantage_data.py
    ../wall_field/control.py ../route_transfer/combined.py ../route_transfer/infer.py
    ../route_transfer/field.py ../sequence_match/samples.py ../tracking/train.py
    ../causal_audit/isolated.py ../corridor_bank/controller.py ../motion_bank/validate.py"""
    return {f:digest(HERE/f) for f in names.split()}


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))
