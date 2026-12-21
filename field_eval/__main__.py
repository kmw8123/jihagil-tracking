"""Run from the repository root with python -B -m field_eval --help."""
import argparse
import json
import sys
import zipfile
from .score import run, InputError


def main(argv=None):
    parser = argparse.ArgumentParser(description="지하길 측정 ZIP의 희소 지점 채점 · 로컬 집계 전용")
    parser.add_argument("--app",required=True,help="지하길 PC 앱 소스 폴더")
    parser.add_argument("--station",choices=("gangnam","ddp","wangsimni"),required=True)
    parser.add_argument("--tracker",choices=("main","hybrid"),default="main",help="기본 추적 또는 경로 복구 실험")
    refs = parser.add_mutually_exclusive_group(required=True)
    refs.add_argument("--node-map",help="지점 번호와 지도 노드를 연결한 로컬 JSON")
    refs.add_argument("--survey",help="독립적으로 측량한 위도, 경도, 층의 로컬 JSON")
    parser.add_argument("recordings",nargs="+",metavar="ZIP",help="같은 역의 서로 다른 측정 기록")
    args = parser.parse_args(argv)
    try:
        results = run(args.app,args.station,args.recordings,node_map=args.node_map,survey=args.survey,tracker=args.tracker)
    except InputError as e:
        print(str(e),file=sys.stderr)
        return 2
    except (OSError,ValueError,KeyError,TypeError,IndexError,ArithmeticError,zipfile.BadZipFile):
        print("원본 앱의 지도 파일, 가중치 또는 측정 자료의 형식을 확인하세요. 집계하지 않았습니다.",file=sys.stderr)
        return 2
    print(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
