"""Joint path and heading hypotheses for the UAH replay."""
from pathlib import Path
import json
from uah_trial.verify import digest

HERE=Path(__file__).resolve().parent
MODES=('full','sparse','none','0','40','80')


def stamps(names):
    return {k:digest(HERE/k) for k in names.split()}


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))
