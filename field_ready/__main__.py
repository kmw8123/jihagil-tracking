"""CLI returning aggregates only, with input-safe errors."""
import argparse
import json
import sys
from . import Invalid
from .audit import run


class Parser(argparse.ArgumentParser):
    def error(self,message):
        raise Invalid('입력 옵션이 잘못됐습니다. --help에서 필요한 항목을 확인하세요.')


def main(argv=None):
    p=Parser(prog='python -m field_ready',description='방문 계획과 현장 ZIP의 일치 및 센서 수신 검사')
    p.add_argument('--app',required=True)
    p.add_argument('--station',required=True,choices=('gangnam','ddp','wangsimni'))
    p.add_argument('--order',required=True)
    p.add_argument('--node-map',required=True)
    p.add_argument('--score',action='store_true',help='모든 순번이 일치할 때만 기존 지도 기준 채점')
    p.add_argument('files',nargs='+')
    try:
        args=p.parse_args(argv)
        report=run(args.app,args.station,args.order,args.node_map,args.files,evaluate=args.score)
        output=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    except Invalid as exc:
        print(str(exc),file=sys.stderr)
        return 2
    except Exception:
        # Upstream parser errors may contain filenames, coordinates, or IDs.
        print('지도, 방문표, 대응표 또는 ZIP을 확인하세요. 개별 입력은 출력하지 않습니다.',file=sys.stderr)
        return 2
    print(output)
    return 0 if report['state']=='aligned' else 1


if __name__=='__main__':
    raise SystemExit(main())
