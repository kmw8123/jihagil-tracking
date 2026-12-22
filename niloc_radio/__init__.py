"""Past-only delayed wireless fixes for an inertial model. All signals stay local."""
from pathlib import Path
import json
from uah_trial.verify import digest

HERE=Path(__file__).resolve().parent
CLOCKS=('delay','later','sparse')
SITES=('universityB','officeC')
METHODS=('inertial','nearest','weighted','memory','sequential','corrected')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def stamps(keys):
    return {k:digest(HERE/k) for k in keys.split()}
