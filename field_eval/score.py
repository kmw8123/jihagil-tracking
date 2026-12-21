"""Offline sparse checkpoint scoring. No user recordings or predictions are written."""
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np

from recorder.bridge import load_signals
from recorder.recording import _metadata, _rows, reference_only
from stationmap import load_station
from tracking.evaluate import evaluate, metrics
from recovery.service import infer
from recovery.refresh import deduplicate, refreshed
from tracking.motion import DT, encode
from tracking.train import xy

MODEL = Path(__file__).resolve().parents[1]/"models/ipin2025"


class InputError(ValueError):
    """Errors with a fixed, non-identifying message suitable for the CLI."""


def _unique(entries):
    obj = {}
    for k,v in entries:
        if k in obj:
            raise InputError("기준점 표에 중복 필드나 번호가 있습니다.")
        obj[k] = v
    return obj


def read_table(file, station_id):
    table = json.loads(Path(file).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(table, dict) or table.get("station") != station_id:
        raise InputError("기준점 표의 역 이름과 지정한 역이 다릅니다.")
    points = table.get("points")
    if not isinstance(points, dict) or not points:
        raise InputError("기준점 표에 points 항목이 필요합니다.")
    if not all(k.isascii() and k.isdigit() and not k.startswith("0") and len(k)<=6 for k in points):
        raise InputError("기준점 번호는 1~999999 사이의 정수로 지정하세요.")
    return {int(k):v for k,v in points.items()}


def load_model():
    raw = (MODEL/"speed.npz").read_bytes()
    manifest = json.loads((MODEL/"fit.json").read_text(encoding="utf-8"))
    if sha256(raw).hexdigest() != manifest["weights_sha256"]:
        raise InputError("가중치 파일과 학습 기록의 체크섬이 다릅니다.")
    from io import BytesIO
    with np.load(BytesIO(raw), allow_pickle=False) as weights:
        return dict(weights)


def _first(recording):
    # Read just the first label. The subsequent rows and mode table are not
    # even parsed until the full trajectory has been produced.
    with zipfile.ZipFile(recording) as z:
        meta = _metadata(z)
        with closing(_rows(z, meta, "labels")) as rows:
            row = next(rows, None)
    if row is None:
        raise InputError("출발 기준점이 없습니다.")
    return meta["session"], (row[0]/1e9, int(row[1]))


def _reference(station, table, survey, t, point):
    if point not in table:
        raise InputError("표에서 찾을 수 없는 지점이 있습니다. 모든 지점의 대응을 확인하세요.")
    item = table[point]
    if not survey:
        if not isinstance(item,str) or item not in station.node_names:
            raise InputError("대응표에 해당 역에 없는 노드가 있습니다.")
        return station.reference(item,t)
    if not isinstance(item,dict):
        raise InputError("측량 표에는 위도, 경도, 층 번호가 필요합니다.")
    lat,lon,level = (item.get(k) for k in ("latitude","longitude","level"))
    if any(type(v) not in (int,float) for v in (lat,lon)) or type(level) is not int:
        raise InputError("측량 좌표에는 도 단위 수치, 층에는 정수를 입력하세요.")
    try:
        station.projection.original_xz([lat,lon])  # Validity check only. No snapping.
    except ValueError:
        raise InputError("측량 기준점이 해당 역의 좌표 변환 범위를 벗어납니다.") from None
    return np.array([t,lat,lon,level],dtype=float)


def _predict(signals, start, geo, model, tracker='main'):
    # Inference sees only the four sensor streams, one initial fix, a static
    # full-station map and the frozen model. No route, mode, label or session ID.
    t0 = start[0]
    if start[3] not in geo["levels"]:
        raise InputError("출발 층이 앱 지도에 없습니다.")
    last = max((v[-1,0] for v in signals.values() if len(v)),default=t0)
    if last-t0 < DT:
        # evaluate() expects a nonempty time base. A missing path must fail
        # every scored checkpoint rather than drop the session.
        return np.array([t0]), np.full((1,3),np.nan)
    obs = encode(signals,t0)
    if tracker=='hybrid':
        path=refreshed(signals,obs,start,geo,model)[0]['hybrid']
    elif tracker=='main':
        gps=deduplicate(signals['GNSS'],obs['t'],start[0])
        path=infer({**signals,'GNSS':gps},obs,start,geo,model)
    else:
        raise InputError("알 수 없는 추적 방식입니다.")
    # The speed net falls back to zero on invalid IMU intervals. A carried
    # state during a signal outage must never be counted as a successful fix.
    path[~obs["valid"]] = np.nan
    return obs["t"],path


def _score(recording, station, table, survey, start, t, path):
    annotations = reference_only(recording)
    labels = annotations["labels"]
    if len(labels)<2:
        raise InputError("출발점 이외의 평가 지점이 필요합니다.")
    if any(a[0]>=b[0] for a,b in zip(labels,labels[1:])):
        raise InputError("기준점 시각은 오름차순이며 서로 달라야 합니다.")
    refs = np.array([_reference(station,table,survey,ns/1e9,int(pid))
                     for ns,pid,_ in labels])
    if not np.array_equal(refs[0],start):
        raise InputError("채점 중 출발 기록이 변경됐습니다.")
    origin = station.geo["origin"]
    errors = evaluate(t,path,refs,origin)
    frozen = np.tile(np.r_[xy(start[None], origin)[0],start[3]],(len(refs)-1,1))
    baseline = evaluate(refs[1:,0],frozen,refs,origin)
    # Use annotation time only when grouping the already-scored errors.
    modes = annotations["modes"]
    if not modes or modes[0][0] != 0:
        raise InputError("휴대 방식과 동작의 첫 기록이 없습니다.")
    ix = np.searchsorted([r[0] for r in modes],[r[0] for r in labels[1:]],side="right")-1
    groups = [f"{modes[i][1]}/{modes[i][2]}" for i in ix]
    return errors,baseline,groups


def aggregate(recordings, station, table, *, survey, model, tracker='main'):
    """Evaluate compatible local sessions in one station, weighting each mark once."""
    errors,baseline = [],[]
    modes = defaultdict(list)
    seen = set()
    for recording in recordings:
        session, (t0,first) = _first(recording)
        if not isinstance(session,str) or not session or session in seen:
            raise InputError("세션 ID가 없거나 동일한 측정 기록을 중복 입력했습니다.")
        seen.add(session)
        start = _reference(station,table,survey,t0,first)
        signals = load_signals(recording)
        t,path = _predict(signals,start,station.geo,model,tracker)
        e,b,groups = _score(recording,station,table,survey,start,t,path)
        errors.append(e)
        baseline.append(b)
        for key,row in zip(groups,e):
            modes[key].append(row)
    if not errors:
        raise InputError("평가할 기록이 없습니다.")
    return {
        "tracker":tracker,
        "reference_type":"survey_wgs84" if survey else "map_node",
        "sessions":len(errors),
        "tracking":metrics(np.vstack(errors)),
        "hold_start":metrics(np.vstack(baseline)),
        "by_carry_motion":{k:metrics(np.vstack(v)) for k,v in sorted(modes.items())},
    }


def run(app_root, station_id, recordings, *, node_map=None, survey=None, tracker='main'):
    if (node_map is None) == (survey is None):
        raise InputError("노드 대응표와 측량 표 중 한 가지만 사용하세요.")
    table = read_table(node_map if survey is None else survey, station_id)
    station = load_station(app_root, station_id)
    return aggregate(recordings,station,table,survey=survey is not None,model=load_model(),tracker=tracker)
