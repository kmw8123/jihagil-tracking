"""Print aggregated counts only. Never print paths or input data on errors."""
import json
import sys

from field_eval.points import NAMES
from field_ready.__main__ import Parser
from threadpoolctl import threadpool_limits
from .study import run
from . import Invalid


def main(argv=None):
    p = Parser(prog='python -m field_motion',description='방문표 사전 검사와 구간별 현장 채점')
    p.add_argument('--app',required=True)
    p.add_argument('--station',required=True,choices=tuple(NAMES))
    p.add_argument('--order',required=True)
    p.add_argument('--node-map',required=True)
    p.add_argument('--survey')
    p.add_argument('--sessions',type=int,required=True)
    p.add_argument('files',nargs='*')
    try:
        with threadpool_limits(limits=1):
            doc = run(**vars(p.parse_args(argv)))
            output = json.dumps(doc,allow_nan=False,indent=2,ensure_ascii=False)
    except Invalid as err:
        print(str(err),file=sys.stderr)
        return 2
    except Exception:
        print('지도와 방문표, 기록 형식 및 대응표를 확인하세요. 입력 내용은 표시하지 않습니다.',file=sys.stderr)
        return 2
    print(output)
    return 0 if doc['state'] in ('planned','aligned') else 1


if __name__=='__main__':
    raise SystemExit(main())
