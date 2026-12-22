"""python -B -m joint_eval --help"""
import argparse
import csv
import json
import sys
import zipfile
from .metrics import evaluate
from .tables import Invalid,app_points,read_rows,recorder_rows


def main(argv=None):
    p=argparse.ArgumentParser(description="기준점과 시설별 이동 구간을 합쳐 로컬에서 채점합니다.")
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoints",help="실측 기준점 CSV 또는 JSONL")
    source.add_argument("--recorder",help="지하길 측정 ZIP 하나")
    p.add_argument("--intervals",required=True,help="평지를 포함하는 정답 구간 CSV 또는 JSONL")
    p.add_argument("--predictions",required=True,help="미리 생성한 예측 CSV 또는 JSONL")
    p.add_argument("--trip",help="ZIP 한 건의 비식별 이동 ID")
    points=p.add_mutually_exclusive_group()
    points.add_argument("--points",help="측정 지점 번호와 미터 위치의 CSV 또는 JSONL")
    points.add_argument("--node-map",help="field_eval 지도 노드 표 JSON")
    points.add_argument("--survey",help="field_eval 독립 측량 표 JSON")
    p.add_argument("--app",help="기존 지도 소스 폴더")
    p.add_argument("--station",choices=("gangnam","ddp","wangsimni"))
    p.add_argument("--per-trip",action="store_true",help="입력 순서별 익명 집계도 출력")
    args=p.parse_args(argv)
    try:
        if args.recorder:
            if not args.trip or not any((args.points,args.node_map,args.survey)):
                raise Invalid("ZIP에는 --trip과 지점 표 한 개가 필요합니다.")
            if args.points:
                if args.app or args.station:
                    raise Invalid("미터 위치 표를 사용하면 --app과 --station은 생략하세요.")
                table=read_rows(args.points,"points")
                source_name="recorder_local_metres"
            else:
                if not args.app or not args.station:
                    raise Invalid("기존 JSON 표를 사용하려면 --app과 --station이 필요합니다.")
                table=app_points(args.app,args.station,args.survey or args.node_map,survey=bool(args.survey))
                source_name="recorder_survey_wgs84" if args.survey else "recorder_map_node"
            marks=recorder_rows(args.recorder,args.trip,table)
        else:
            if any((args.trip,args.points,args.node_map,args.survey,args.app,args.station)):
                raise Invalid("일반 기준점 표와 측정 앱 전용 옵션을 섞을 수 없습니다.")
            marks=read_rows(args.checkpoints,"checkpoints")
            source_name="local_metres"
        result=evaluate(marks,read_rows(args.intervals,"intervals"),
                        read_rows(args.predictions,"predictions"),per_trip=args.per_trip)
    except Invalid as exc:
        print(str(exc),file=sys.stderr)
        return 2
    except (OSError,ValueError,TypeError,KeyError,IndexError,OverflowError,csv.Error,zipfile.BadZipFile):
        print("파일이나 표 형식을 확인하세요. 불완전한 채점 결과는 출력하지 않습니다.",file=sys.stderr)
        return 2
    print(json.dumps(dict(reference_type=source_name,**result),indent=2,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
