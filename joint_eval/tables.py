"""Strict CSV/JSONL readers and scoring-only recorder reference conversion."""
import csv
import json
from math import isfinite
from pathlib import Path
import re


class Invalid(ValueError):
    """Contains only non-identifying validation messages."""


FIELDS={
    "checkpoints":("trip","t_ns","x_m","y_m","floor"),
    "intervals":("trip","start_ns","end_ns","facility","direction"),
    "predictions":("trip","t_ns","available_ns","x_m","y_m","floor","facility","direction"),
    "points":("point_id","x_m","y_m","floor"),
}
FACILITIES=("flat","stairs","elevator","escalator")
DIRECTIONS=("level","up","down")


def _unique(items):
    d={}
    for k,v in items:
        if k in d:
            raise Invalid("중복 필드가 있습니다.")
        d[k]=v
    return d


def _columns(cols,kind):
    if len(set(cols))!=len(cols) or set(cols)!=set(FIELDS[kind]):
        raise Invalid("입력 열의 이름과 개수를 확인하세요.")


def read_rows(path,kind):
    """No automatic unit guessing. CSV has a header, JSONL one object per line."""
    path=Path(path)
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        if path.suffix.lower()==".csv":
            reader=csv.reader(f,strict=True)
            names=next(reader,[])
            _columns(names,kind)
            for cells in reader:
                if len(cells)!=len(names):
                    raise Invalid("CSV 열이 누락되거나 남습니다.")
                yield dict(zip(names,cells))
        elif path.suffix.lower()==".jsonl":
            for line in f:
                item=json.loads(line,object_pairs_hook=_unique)
                if not isinstance(item,dict):
                    raise Invalid("JSONL의 각 줄에는 객체 하나가 필요합니다.")
                _columns(item.keys(),kind)
                yield item
        else:
            raise Invalid("CSV 또는 JSONL 형식을 사용하세요.")


def integer(value):
    if type(value) is int:
        return value
    if not isinstance(value,str) or not re.fullmatch(r"-?[0-9]+",value):
        raise Invalid("시간·층·지점 번호에는 정수가 필요합니다.")
    return int(value)


def number(value):
    if type(value) not in (int,float,str):
        raise Invalid("좌표는 미터 단위 숫자여야 합니다.")
    try:
        v=float(value)
    except (ValueError,OverflowError):
        raise Invalid("좌표를 확인하세요.") from None
    if not isfinite(v):
        raise Invalid("유한한 좌표가 필요합니다.")
    return v


def normalized(rows,kind):
    """Normalize rows supplied either directly or through the two file readers."""
    for row in rows:
        _columns(row.keys(),kind)
        pred=kind=="predictions"
        item={}
        for key,value in row.items():
            if key=="trip":
                if not isinstance(value,str) or not value or value!=value.strip():
                    raise Invalid("비어 있지 않은 이동 ID가 필요합니다.")
                item[key]=value
            elif key.endswith("_ns"):
                item[key]=integer(value)
                if item[key]<0:
                    raise Invalid("상대 시각은 음수가 될 수 없습니다.")
            elif pred and value in (None,"","unknown"):
                item[key]=None
            elif key in ("x_m","y_m"):
                item[key]=number(value)
            elif key in ("floor","point_id"):
                item[key]=integer(value)
            elif key=="facility" and value in FACILITIES:
                item[key]=value
            elif key=="direction" and value in DIRECTIONS:
                item[key]=value
            else:
                raise Invalid("시설 또는 방향 분류를 확인하세요.")
        if kind in ("predictions","intervals"):
            f,d=item["facility"],item["direction"]
            if f is not None and d is not None and (f=="flat")!=(d=="level"):
                raise Invalid("flat은 level, 층간 시설은 up 또는 down입니다.")
        if pred and item["available_ns"]<item["t_ns"]:
            raise Invalid("예측이 생성되기 전에 공개될 수 없습니다.")
        yield item


def recorder_rows(archive,trip,point_rows):
    """Resolve manual point IDs only. Never derive facility truth from a mode selector."""
    from recorder.recording import reference_only

    points={}
    for item in normalized(point_rows,"points"):
        pid=item.pop("point_id")
        if not 1<=pid<=999999 or pid in points:
            raise Invalid("중복되거나 잘못된 지점 번호입니다.")
        points[pid]=item
    labels=reference_only(archive)["labels"]
    for t_ns,pid,_ in labels:
        if int(pid) not in points:
            raise Invalid("위치 표에서 찾을 수 없는 측정 지점이 있습니다.")
        yield dict(trip=trip,t_ns=t_ns,**points[int(pid)])


def app_points(app,station,table_path,*,survey):
    """Read a local field_eval table in the same frame as tracking.train.xy."""
    from field_eval.score import read_table
    from stationmap import load_station
    import numpy as np
    from tracking.train import xy

    source=load_station(app,station)
    table=read_table(table_path,station)
    for pid,value in table.items():
        if survey:
            if not isinstance(value,dict):
                raise Invalid("측량 표의 좌표가 누락되었습니다.")
            ll=[number(value["latitude"]),number(value["longitude"])]
            source.projection.original_xz(ll)
            floor=integer(value["level"])
        else:
            _,lat,lon,level=source.reference(value)
            ll=[lat,lon]
            floor=int(level)
        x,y=xy(np.array([[0.,*ll,floor]]),source.geo["origin"])[0]
        yield dict(point_id=pid,x_m=float(x),y_m=float(y),floor=floor)
