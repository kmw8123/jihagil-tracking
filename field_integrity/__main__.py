"""Audit local ZIPs or score a complete, accepted collection with the existing model."""
import argparse
import json
import sys
from zipfile import BadZipFile

from field_eval import score
from .audit import ROLES, Rejected, checked, inspect


def run(a):
    groups = {k:getattr(a,k) for k in ROLES if getattr(a,k)}
    if not a.app:
        return {"integrity":inspect(groups,magnetic=a.magnetic)}
    files,report = checked(groups,magnetic=a.magnetic)
    if a.magnetic:
        from magnetic_visits import field
        from stationmap import load_station
        table = score.read_table(a.survey or a.node_map,a.station)
        station = load_station(a.app,a.station)
        result = field.aggregate(files["reference"],files["evaluate"],station,table,
                                 bool(a.survey),field.models())
    else:
        result = score.run(a.app,a.station,files["evaluate"],node_map=a.node_map,
                           survey=a.survey,tracker=a.tracker)
    return {"integrity":report,"score":result}


def main(argv=None):
    p = argparse.ArgumentParser(description="현장 측정 시각·중복 검사. --app 지정 시 통과한 묶음만 채점")
    for role in ROLES:
        p.add_argument("--"+role,metavar="ZIP",action="append")
    p.add_argument("--magnetic", action="store_true",help="자기장·회전벡터 사용")
    p.add_argument("--app")
    p.add_argument("--station",choices=("gangnam","ddp","wangsimni"))
    p.add_argument("--tracker",choices=("main","hybrid"),default="main")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--node-map")
    g.add_argument("--survey")
    a = p.parse_args(argv)
    if not any(getattr(a,r) for r in ROLES):
        p.error("측정 파일을 하나 이상 지정하세요.")
    if a.app:
        if not (a.evaluate and a.station and (a.survey or a.node_map)):
            p.error("채점 시 평가 파일, 역, 지점 표가 필요합니다.")
        if bool(a.reference)!=a.magnetic or (a.magnetic and a.tracker!="main"):
            p.error("자기장 채점은 --magnetic 및 --reference를 함께 지정하고 --tracker를 생략하세요.")
    elif a.station or a.survey or a.node_map or a.tracker!="main":
        p.error("채점할 때는 --app을 지정하세요.")
    try:
        result = run(a)
    except Rejected as e:
        result = {"integrity":e.report}
    except (OSError,ValueError,TypeError,IndexError,KeyError,ArithmeticError,BadZipFile):
        print("측정 파일, 지도 또는 가중치를 확인하세요. 채점하지 않았습니다.",file=sys.stderr)
        return 2
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    return 0 if result["integrity"]["accepted"] else 1


if __name__=="__main__":
    raise SystemExit(main())
