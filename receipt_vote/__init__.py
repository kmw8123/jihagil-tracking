"""Count new receiver support for the final correction stage only."""
from pathlib import Path
from uah_trial.verify import digest
import json

HERE=Path(__file__).resolve().parent
METHODS=('original','arrivals','separate','parallel')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def sources():
    keys=('__init__.py PLAN.md run.py votes.py ../route_transfer/online.py '
          '../route_transfer/infer.py ../route_transfer/online_check.py ../route_transfer/combined.py '
          '../route_transfer/combined.json ../route_transfer/levels.py ../route_transfer/handoff.py '
          '../signal_sequence/history.py ../signal_sequence/prepare.py ../slot_signal/extract.py '
          '../route_transfer/evaluate.py ../paired/score.py ../recorder_channels/evaluate.py')
    return {k:digest(HERE/k) for k in keys.split()}
