"""Desktop conversion of jihagil.walk.v2 exports into segregated IMU and weak supervision."""
import csv
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import io
from .align import segment_poses, align, local_motion
from .windows import inputs, labels, pressure_screen
from .dataset import build_indexes


def _assign(manifest, station, split):
    if manifest and (station or split):
        raise ValueError("Use either a manifest or a common station/split")
    stations = {}
    assigned = {}
    rows = io.records(manifest, "session_id,station_id,split") if manifest else [
        dict(session_id="default", station_id=station or "unknown", split=split or "unassigned")]
    for r in rows:
        sid = io.identifier(r["session_id"])
        st, sp = io.identifier(r["station_id"]), r["split"]
        if sid in assigned or sp not in ("train", "val", "test", "unassigned"):
            raise ValueError("Duplicate assignment or unknown split")
        if sp != "unassigned":
            if st.casefold() == "unknown" or stations.setdefault(st.casefold(), sp) != sp:
                raise ValueError("Missing station or station overlaps train/val/test")
        assigned[sid] = st, sp
    return assigned


def _supervision(controls, exclusions):
    refs, masks = {}, {}
    for r in io.records(controls, "session_id,t_ns,x_m,y_m,z_m,role,sigma_m"):
        sid, t = io.identifier(r["session_id"]), int(r["t_ns"])
        point = np.array([float(r[key]) for key in ("x_m", "y_m", "z_m")])
        role, sigma = r["role"], float(r["sigma_m"])
        if role not in ("anchor", "check") or not 0 < sigma <= 100 or not (
                np.abs(point) < 1e7).all() or t < 0 or t in refs.get(sid, {}):
            raise ValueError("Invalid/duplicate survey event")
        refs.setdefault(sid, {})[t] = dict(t_ns=t, point=point, role=role, sigma_m=sigma)
    for r in io.records(exclusions, "session_id,start_ns,end_ns"):
        sid = io.identifier(r["session_id"])
        a, b = int(r["start_ns"]), int(r["end_ns"])
        if not 0 <= a < b:
            raise ValueError("Invalid exclusion interval")
        masks.setdefault(sid, []).append((a, b))
    return {k: [d[t] for t in sorted(d)] for k, d in refs.items()}, masks


def _csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(header.split(","))
        for row in rows:
            out.writerow(["" if not np.isfinite(v) else v for v in row])


def _json(path, values):
    with path.open("x", encoding="utf-8") as f:
        json.dump(values, f, indent=2, ensure_ascii=False, allow_nan=False)


def _convert(src, m, out, station, split, refs, excludes, seen):
    sid, d = m["session_id"], m["duration_ns"]
    data, fixes, fingerprint, approx, marks = io.read(src, m)
    if not d and m["status"] == "interrupted":
        d = int(max([1, *marks, fixes["location_recv_ns"].max(initial=0),
                     *(rows[:,1].max(initial=0) for rows in data.values())]))
    if any(c["t_ns"] > d for c in refs) or any(b > d for _, b in excludes):
        raise ValueError("Survey or exclusion outside duration")
    if (len(data["acc"]) or len(data["gyro"])) and fingerprint in seen:
        raise ValueError("Duplicate IMU trace, prohibited across sessions")
    seen.add(fingerprint)
    t, xyz, ids, cuts = segment_poses(data["pose"], excludes)
    x = inputs(data, d, platform=m["platform"])
    x.update(fixes)
    extra, risk, vertical = pressure_screen(x, data, t, xyz, ids)
    if extra:
        t, xyz, ids, cuts = segment_poses(data["pose"], excludes + extra)
    xyz, max_shift = local_motion(t, xyz, ids)
    corrected, checks, nfit, nref = align(t, xyz, ids, refs)
    complete = m["status"] == "complete"
    y = labels(x, data, t, xyz, ids, corrected, approx, complete, risk, vertical)
    n = int(y["valid"].sum())
    warn = []
    fake = bool(m.get("synthetic", False))
    if fake:
        warn.append("합성 시험 자료")
    if split == "unassigned":
        warn.append("역 또는 학습 구분 미배정")
    if not complete:
        warn.append("중단·오류 기록은 학습 제외")
    if approx:
        warn.append("카메라 시계 동기화 미확인 · 시각은 근사치")
    if not len(data["baro"]):
        warn.append("기압 없음 · 수직 변위 검증 불가")
    elif x["baro_valid"].size and not x["baro_valid"].any():
        warn.append("기압 기록은 있으나 실시간 입력으로 유효한 표본 없음")
    if cuts:
        warn.append(f"추적 중 시간 공백·급변으로 {cuts}회 구간 분리")
    if y["pressure_conflict"].any():
        warn.append("기압과 카메라 높이 변화 충돌 구간 제외")
    if nfit < nref:
        warn.append(f"독립 기준점 {nref - nfit}개 보정 미사용")
    if not n:
        warn.append("학습 가능한 연속 구간 없음")
    if nfit == 0:
        warn.append("기준점 정합 없음 · 상대 이동만 사용")
    if not checks:
        warn.append("독립 검증점 없음 · 절대 오차 미확인")
    target = out / ("session-" + sid)
    target.mkdir()
    with (target / "inputs.npz").open("xb") as f:
        np.savez_compressed(f, **x)
    with (target / "labels.npz").open("xb") as f:
        np.savez_compressed(f, **y)
    _csv(target / "trajectory.csv", "t_ns,segment_id,right_m,forward_m,up_m,east_m,north_m,height_m",
         ((i, j, *a, *b) for i, j, a, b in zip(t, ids, xyz, corrected)))
    _csv(target / "checks.csv", "t_ns,x_m,y_m,z_m,sigma_m,est_x_m,est_y_m,est_z_m,h_error_m,v_error_m", checks)
    with (target / "controls_template.csv").open("x", encoding="utf-8", newline="") as f:
        template = csv.writer(f)
        template.writerow("session_id,t_ns,x_m,y_m,z_m,role,sigma_m".split(","))
        template.writerows([sid, mark, "", "", "", "", ""] for mark in marks)
    valid_checks = [float(row[-2]) for row in checks if np.isfinite(row[-2])]
    v_checks = [float(row[-1]) for row in checks if np.isfinite(row[-1])]
    if checks and len(valid_checks) < len(checks):
        warn.append("대응하는 궤적이 없는 독립점 포함")
    if approx and checks:
        warn.append("시각 근사로 검증점 오차는 참고용")
    report = dict(
        schema="jihagil.weak.v1", session_id=sid, platform=m["platform"], station_id=station,
        smoothing_max_m=max_shift, checks_horizontal_within_1m=sum(e <= 1 for e in valid_checks),
        checks_horizontal_p95_m=float(np.percentile(valid_checks, 95)) if valid_checks else None,
        checks_vertical_p95_m=float(np.percentile(v_checks, 95)) if v_checks else None,
        checks_overall_3d_within_1m=sum(float(np.hypot(h,v))<=1 for h,v in zip(valid_checks,v_checks)),
        pose_time_coverage=float(np.diff(t)[(ids[:-1]>=0)&(ids[:-1]==ids[1:])].sum()/d),
        split=split, status=m["status"], duration_ns=d,
        usable=bool(n), training_eligible=bool(n and split == "train" and not fake),
        synthetic=fake, clock_approximate=approx, imu_sha256=fingerprint,
        windows=n, total_windows=len(y["valid"]), segments=int(ids.max(initial=-1)) + 1,
        pose_tracking_fraction=float((ids >= 0).sum() / max(1, len(ids))),
        baro_input_fraction=float(x["baro_valid"].mean()) if x["baro_valid"].size else 0.,
        quality_mean=float(y["quality"][y["valid"]].mean()) if n else 0.,
        map_windows=int(y["map_valid"].sum()), vertical_windows=int(y["vertical_valid"].sum()),
        pressure_conflicts=int(y["pressure_conflict"].sum()),
        pose_count=len(t), location_count=len(fixes["location"]), waypoint_count=len(marks),
        acc_count=len(data["acc"]), gyro_count=len(data["gyro"]),
        baro_count=len(data["baro"]), mag_count=len(data["mag"]),
        anchors_used=nfit, anchors_total=nref, checks_total=len(checks),
        checks_matched=len(valid_checks), checks_horizontal_median_m=(
            float(np.median(valid_checks)) if valid_checks else None),
        reference_type="weak_vio", warnings=warn, npz=str(target / "inputs.npz"),
        labels=str(target / "labels.npz"), trajectory=str(target / "trajectory.csv"),
        checks=str(target / "checks.csv"), controls_template=str(target / "controls_template.csv"))
    _json(target / "meta.json", report)
    return report


def process_batch(source, out, manifest=None, controls=None, station_id=None,
                  split=None, exclusions=None):
    """Convert a directory tree or zip to a new output. No online operations."""
    assigned = _assign(manifest, station_id, split)
    refs, masks = _supervision(controls, exclusions)
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("새 출력 폴더를 선택하세요.")
    out.mkdir(parents=True, exist_ok=True)
    sessions, errors, known, seen = [], [], set(), set()
    queue = []
    expected = (ValueError, OSError, BadZipFile, csv.Error, RuntimeError, OverflowError)
    for k, src in enumerate(io.sources(source), 1):
        try:
            m = io.metadata(src)
        except expected as e:
            errors.append(f"#{k} · {e}")
            continue
        key = m["session_id"].casefold()
        if key in known:
            errors.append(f"#{k} · Duplicate session ID")
            continue
        known.add(key)
        queue.append((k, src, m))
    for k, src, m in queue:
        sid = m["session_id"]
        st, sp = assigned.get(sid if manifest else "default", ("unknown", "unassigned"))
        try:
            sessions.append(_convert(src, m, out, st, sp, refs.get(sid, []), masks.get(sid, []), seen))
        except expected as e:
            errors.append(f"#{k} · {sid} · {e}")
    if not queue and not errors:
        errors.append("세션을 찾을 수 없습니다.")
    report = dict(sessions=sessions, errors=errors, windows=sum(r["windows"] for r in sessions),
                  report=str(out / "report.json"))
    report["indexes"] = build_indexes(report)
    _json(out / "report.json", report)
    return report
