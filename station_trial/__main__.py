"""Read local JSON documents and print anonymous aggregate JSON only."""
import argparse
import json
from pathlib import Path
import sys
from . import evaluate,parse,inventory


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m station_trial')
    parser.add_argument('stations')
    for k in ('plan','survey','predictions','observations','review'):
        parser.add_argument('--'+k)
    options = vars(parser.parse_args(argv))
    try:
        def read(path):
            return parse(Path(path).read_text(encoding='utf-8-sig'))
        ids = read(options.pop('stations'))
        files = {k:read(f) for k,f in options.items() if f is not None}
        if type(ids) is not list or (files and not {'plan','survey','predictions','observations'}<=set(files)):
            raise ValueError()
        result = evaluate(ids,**files) if files else inventory(ids)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,sort_keys=True))
        return 0
    except (OSError,ValueError,TypeError,OverflowError,KeyError):
        print('Station trial input invalid. No scores issued.',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
