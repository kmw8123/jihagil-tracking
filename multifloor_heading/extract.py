"""IPIN Track 3 훈련 및 검증 기록에서 Android AHRS 벡터만 외부 캐시에 추출한다.

실행 예시
python -B -m multifloor_heading.extract <외부_캐시> --archive25 <2025_ZIP>
--parts validation 지정 시 검증만 처리한다. 출력은 YEAR/ahrs/ID.npz의 a 배열이다.
ACCE와 동일한 앱 시각(초)과 Quat(2,3,4) 순이다. 센서 시계, 오일러각, 위치를 넣지 않는다.
시각순으로 안정 정렬하고 같은 시각에 받은 값은 모두 남긴다. 결측은 (0, 4) 배열이다.
2025년 ZIP의 02 - Testing은 분할 원장상 검증 자료다. 별도 최종 평가 폴더는 읽지 않는다.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EARLY = ("01-Logfiles/01-Training/", "01-Logfiles/02-Validation/")
PREFIX = {
    "2019": EARLY,
    "2020": EARLY,
    "2022": ("01 Logfiles/01 IPIN2022_T3_TrainingData (training)/",
             "01 Logfiles/02 IPIN2022_T3_TestingTrials (validation)/"),
    "2025": ("01 Logfiles/01 - Training/", "01 Logfiles/02 - Testing/"),
}
PARTS = ("train", "validation")
HEADER = (b"AHRS;AppTimestamp(s);SensorTimestamp(s);PitchX(deg);RollY(deg);"
          b"YawZ(deg);Quat(2);Quat(3);Quat(4);Accuracy(int)")
ROW = re.compile(rb"AHRS;([^\n\r]+)")


def check_axes(q, angles):
    # 헤더가 없는 파일은 ZXY 회전행렬로 복원한 PitchX, RollY, YawZ도 대조한다.
    x, y, z = q.T
    w = np.sqrt(np.maximum(0, 1 - x*x - y*y - z*z))
    pitch = np.arcsin(np.clip(2*(y*z + w*x), -1, 1))
    roll = np.arctan2(2*(w*y - x*z), 1 - 2*(x*x + y*y))
    yaw = np.arctan2(2*(w*z - x*y), 1 - 2*(x*x + z*z))
    delta = np.rad2deg(np.column_stack((pitch, roll, yaw))) - np.asarray(angles, float)
    if not (np.abs((delta + 180) % 360 - 180) < 0.05).all():
        raise ValueError("AHRS vector columns disagree with orientation")


def parse(blob, headerless=False):
    # 2025 validation-001은 헤더가 없어 원본 해시와 10열 구조, 각도까지 대조한다.
    rows, angles = [], []
    for m in ROW.finditer(blob):
        if m.start() and blob[m.start() - 1] not in (10, 13):
            continue
        v = m[1].split(b";")
        if len(v) != 9:
            raise ValueError("Unexpected AHRS width")
        rows.append((float(v[0]), float(v[5]), float(v[6]), float(v[7])))
        if headerless:
            angles.append(v[2:5])
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite AHRS records")
    if rows and headerless:
        check_axes(a[:, 1:], angles)
    elif rows and HEADER not in blob[:8192]:
        raise ValueError("Unexpected AHRS header")
    return a[np.argsort(a[:, 0], kind="stable")]


def write(path, a):
    def verify(p):
        with np.load(p, allow_pickle=False) as f:
            if f.files != ["a"] or not np.array_equal(a, f["a"]):
                raise ValueError(f"AHRS mismatch in {path.name}")
    if path.exists():
        verify(path)
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        np.savez_compressed(f, a=a)
    try:
        verify(temp)
        temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)


def extract(cache, year, part, archive):
    prefix = f"{year}_IPIN_Competition_Track03/" + PREFIX[year][PARTS.index(part)]
    records = json.loads((ROOT / "models" / ("ipin" + year) / "splits.json").read_text(
        encoding="utf8"))["splits"][part]
    out = (cache / year / "ahrs").resolve()
    if out.is_relative_to(ROOT) or not out.is_relative_to(cache.resolve()):
        raise ValueError("An external cache directory is required")
    out.mkdir(parents=True, exist_ok=True)
    total = empty = over = 0
    with ZipFile(archive) as z:
        members = [i for i in z.infolist() if i.filename.startswith(prefix)
                   and i.filename.lower().endswith(".txt")]
        index = {sha256(i.filename.encode()).hexdigest(): i for i in members}
        if len(members) != len(index) or len({r["source_id"] for r in records}) != len(records):
            raise ValueError("Duplicate source")
        for i, r in enumerate(records):
            ident = r["id"]
            if ident != f"{part}-{i:03}" or r["source_id"] not in index:
                raise ValueError("Unexpected source_id or record ID")
            blob = z.read(index[r["source_id"]])
            if sha256(blob).hexdigest() != r["sha256"]:
                raise ValueError(f"Source mismatch in {ident}")
            a = parse(blob, (year, ident) == ("2025", "validation-001"))
            write(out / (ident + ".npz"), a)
            total += len(a)
            empty += int(len(a) == 0)
            over += int((np.linalg.norm(a[:, 1:], axis=1) > 1.0001).sum())
    print(year, part, dict(files=len(records), rows=total, empty=empty, norm_over=over), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--archive25", type=Path)
    cli.add_argument("--years", nargs="+", choices=PREFIX, default=tuple(PREFIX))
    cli.add_argument("--parts", nargs="+", choices=PARTS, default=("validation", "train"))
    args = cli.parse_args()
    for part in args.parts:
        for year in args.years:
            archive = args.cache / f"{year}_IPIN_Competition_Track03.zip"
            if year == "2025" and args.archive25:
                archive = args.archive25
            extract(args.cache, year, part, archive)


if __name__ == "__main__":
    main()
