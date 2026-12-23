"""Held-route correction experiment. No development label is used in fitting."""
from pathlib import Path
import json
from uah_trial.verify import digest, check

HERE=Path(__file__).resolve().parent
MODES=('research','phone')
SITES=('2018','2019','2020','2022','2025')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def stamp(names):
    return {k:digest(HERE/k) for k in names.split()}


def save(name,d):
    f=HERE/(name+'.json')
    if f.exists():
        check(read(name)==d,'Changed result '+name)
        return
    data=json.dumps(d,allow_nan=False,indent=2)+'\n'
    check(len(data.encode())<190000,'Large report')
    with f.open('x',encoding='utf8',newline='\n') as w:
        w.write(data)


def source():
    return stamp("""__init__.py features.py train.py PLAN.md ../history_rank/train.py
    ../history_rank/estimator.py ../history_rank/survey.py ../history_rank/survey.json
    ../history_rank/fit.json ../signal_match/motion.py ../screen_shift/alternative.json""")
