"""Fixed-motion Wi-Fi and BLE ablation, IPIN development only."""
from pathlib import Path
import json
from uah_trial.verify import check, digest

HERE = Path(__file__).resolve().parent
CASES = ('none', 'wifi', 'ble', 'full')
SITES = ('2018', '2019', '2020', '2022', '2025')


def read(name):
    return json.loads((HERE / (name + '.json')).read_text('utf8'))


def version():
    dependencies = """__init__.py PLAN.md replay.py
    ../radio_budget/run.py ../radio_budget/validation_lock.json ../radio_budget/validation.json
    ../corridor_bank/combined.py ../corridor_bank/model.npz ../corridor_bank/release.json
    ../corridor_bank/realtime.py ../signal_path/prepare.py ../signal_match/features.py
    ../vertical_stride/guard.py ../vertical_stride/guard.json ../vertical_stride/training.json
    ../walking_signal/radio.py ../slot_signal/stress.py ../causal_audit/isolated.py
    ../segment_motion/prepare.py ../segment_motion/comparison.json
    ../paired/score.py ../pressure_pair/evaluate.py ../tracking/evaluate.py"""
    return {key: digest(HERE / key) for key in dependencies.split()}
