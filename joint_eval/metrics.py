"""Score snapshots and facility events on a monotonic clock. No fitting or interpolation."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from math import hypot

from .tables import FACILITIES,Invalid,normalized

FRESH_NS=501_000_000
POINT_KEYS=("horizontal_3m","horizontal_5m","floor","facility","direction","facility_direction",
            "position_floor_3m","position_floor_5m","joint_3m","joint_5m")
EVENT_KEYS=("facility","direction","facility_direction","at_end_facility_direction")


def _ratio(success,total):
    return {"count":int(success),"total":int(total),
            "pct":round(100*success/total,2) if total else None}


def _by_trip(rows,kind):
    by=defaultdict(list)
    for r in normalized(rows,kind):
        by[r["trip"]].append(r)
    return by


def _strict(rows,key):
    return all(a[key]<b[key] for a,b in zip(rows,rows[1:]))


def _validate(marks,spans,fixes):
    if len(marks)<2 or not _strict(marks,"t_ns"):
        raise Invalid("각 이동은 출발을 포함해 시각이 다른 순차 기준점 두 개 이상이 필요합니다.")
    if not spans or any(v["end_ns"]<=v["start_ns"] for v in spans):
        raise Invalid("양의 길이를 가진 시설 구간이 필요합니다.")
    if any(a["end_ns"]!=b["start_ns"] for a,b in zip(spans,spans[1:])):
        raise Invalid("구간의 겹침이나 공백을 확인하세요. 평지 구간도 명시하세요.")
    if spans[0]["start_ns"]!=marks[0]["t_ns"] or spans[-1]["end_ns"]!=marks[-1]["t_ns"]:
        raise Invalid("구간 범위가 첫 기준점부터 마지막 기준점까지와 일치해야 합니다.")
    if not _strict(fixes,"t_ns") or not _strict(fixes,"available_ns"):
        raise Invalid("예측과 공개 시각은 각각 증가해야 합니다. 동일 시각에는 최종 출력 하나만 지정하세요.")


def _at(fixes,arrival,t):
    """Latest already available prediction. Stale and explicit unknown supersede old fixes."""
    i=bisect_right(arrival,t)-1
    if i<0 or t-fixes[i]["t_ns"]>FRESH_NS:
        return {}
    return fixes[i]


def _mark(count,point,truth,fix):
    has_xy=fix.get("x_m") is not None and fix.get("y_m") is not None
    d=hypot(point["x_m"]-fix["x_m"],point["y_m"]-fix["y_m"]) if has_xy else float("inf")
    same=fix.get("floor")==point["floor"]
    facility=fix.get("facility")==truth["facility"]
    direction=fix.get("direction")==truth["direction"]
    count["n"]+=1
    count["no_fresh_output"]+=not fix
    count["unknown_xy"]+=not has_xy
    count["unknown_floor"]+=fix.get("floor") is None
    count["unknown_facility"]+=fix.get("facility") is None
    count["unknown_direction"]+=fix.get("direction") is None
    count["floor"]+=same
    count["facility"]+=facility
    count["direction"]+=direction
    count["facility_direction"]+=facility and direction
    for m in (3,5):
        count[f"horizontal_{m}m"]+=d<=m
        count[f"position_floor_{m}m"]+=d<=m and same
        count[f"joint_{m}m"]+=d<=m and same and facility and direction


def _event(span,fixes,arrival):
    """Strict majority by duration, with unknown/stale time retained in the denominator."""
    a,b=span["start_ns"],span["end_ns"]
    f,d=span["facility"],span["direction"]
    out=Counter(n=1)
    times=Counter()
    # Only forward-held available outputs. No backward assignment and no
    # extrapolation past the next update or the freshness horizon.
    for j in range(max(0,bisect_right(arrival,a)-1),bisect_left(arrival,b)):
        p=fixes[j]
        right=min(b,arrival[j+1] if j+1<len(arrival) else b,p["t_ns"]+FRESH_NS)
        dt=right-max(a,arrival[j])
        if dt<=0:
            continue
        u,v=p["facility"],p["direction"]
        if u is not None and v is not None:
            times["known"]+=dt
        if u==f:
            times["facility"]+=dt
        if v==d:
            times["direction"]+=dt
        if (u,v)==(f,d):
            times["facility_direction"]+=dt
        if u in FACILITIES[1:] or v in ("up","down"):
            times["vertical"]+=dt
    duration=b-a
    for key in EVENT_KEYS[:3]:
        out[key]=int(2*times[key]>duration)
    last=_at(fixes,arrival,b)
    out["at_end_facility_direction"]=int((last.get("facility"),last.get("direction"))==(f,d))
    out["unknown_majority"]=int(2*times["known"]<=duration)
    out["vertical_majority"]=int(2*times["vertical"]>duration)
    if f=="flat":
        out["false_positive_any_duration"]=int(times["vertical"]>0)
        out["false_positive_majority"]=int(2*times["vertical"]>duration)
        out["false_positive_at_end"]=int(last.get("facility") in FACILITIES[1:] or last.get("direction") in ("up","down"))
        out["false_positive_ns"]=times["vertical"]
        out["flat_ns"]=duration
    return out


def _summarize(points,events):
    def event_score(counter):
        return {k:_ratio(counter[k],counter["n"]) for k in (*EVENT_KEYS,"unknown_majority")}
    flat=events["flat"]
    vertical=sum((events[k] for k in FACILITIES[1:]),Counter())
    scores={key:_ratio(points[key],points["n"]) for key in POINT_KEYS}
    for key in ("no_fresh_output","unknown_xy","unknown_floor","unknown_facility","unknown_direction"):
        scores[key]=points[key]
    return dict(checkpoints=scores,intervals=event_score(flat+vertical),
                vertical_intervals=event_score(vertical),
                vertical_detection={
                    "detected":_ratio(vertical["vertical_majority"],vertical["n"]),
                    "missed":_ratio(vertical["n"]-vertical["vertical_majority"],vertical["n"])},
                by_facility={k:event_score(events[k]) for k in FACILITIES},
                flat_false_positives={
                    "any":_ratio(flat["false_positive_any_duration"],flat["n"]),
                    "majority":_ratio(flat["false_positive_majority"],flat["n"]),
                    "at_end":_ratio(flat["false_positive_at_end"],flat["n"]),
                    "duration_ns":_ratio(flat["false_positive_ns"],flat["flat_ns"])})


def evaluate(checkpoints,intervals,predictions,*,per_trip=False):
    """Use an existing immutable prediction stream. Input dictionaries follow tables.FIELDS."""
    marks=_by_trip(checkpoints,"checkpoints")
    spans=_by_trip(intervals,"intervals")
    fixes=_by_trip(predictions,"predictions")
    if not marks or set(spans)!=set(marks) or not set(fixes)<=set(marks):
        raise Invalid("기준점과 시설 구간의 이동 ID가 다르거나 예상 밖의 예측 ID가 있습니다.")
    all_points=Counter()
    all_events={k:Counter() for k in FACILITIES}
    success=Counter()
    details=[]
    for key,points in marks.items():
        segments=spans[key]
        stream=fixes[key]
        _validate(points,segments,stream)
        # Observations prior to the known start do not count as new fixes.
        stream=[p for p in stream if p["t_ns"]>=points[0]["t_ns"]]
        arrival=[p["available_ns"] for p in stream]
        ends=[s["end_ns"] for s in segments]
        counts=Counter()
        groups={k:Counter() for k in FACILITIES}
        for mark in points[1:]:
            t=mark["t_ns"]
            # Landing at the precise end belongs to the interval just completed.
            truth=segments[bisect_left(ends,t)]
            _mark(counts,mark,truth,_at(stream,arrival,t))
        for span in segments:
            groups[span["facility"]].update(_event(span,stream,arrival))
        all_points.update(counts)
        for f in FACILITIES:
            all_events[f].update(groups[f])
        for measure in EVENT_KEYS:
            success[measure]+=all(c[measure]==c["n"] for c in groups.values())
        if per_trip:
            details.append(dict(index=len(details)+1,**_summarize(counts,groups)))
    result=dict(trips=len(marks),excluded_starts=len(marks),fresh_ns=FRESH_NS,
                **_summarize(all_points,all_events),
                all_intervals_correct_per_trip={k:_ratio(success[k],len(marks)) for k in EVENT_KEYS})
    if per_trip:
        result["per_trip"]=details
    return result
