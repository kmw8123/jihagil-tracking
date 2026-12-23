"""Short, directed horizontal motion from a registered start."""
from pathlib import Path
import json
from pressure_pair import check,digest
HERE=Path(__file__).resolve().parent


def stamp(names):
    return {n:digest(HERE/n) for n in names.split()}


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def save(name,report):
    f=HERE/(name+'.json')
    if f.exists():
        check(read(name)==report,'Report changed '+name)
        return
    with f.open('x',encoding='utf8',newline='\n') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
