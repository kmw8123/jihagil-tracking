"""Deterministic ZIP-only reproducer. Never load a map, weights or user data."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from magnetic_visits.check_field import sample, field
from recorder.bridge import load_signals
from signal_match.features import magnetic
from tracking.motion import encode
from .audit import inspect

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/"synthetic.json"
SOURCES = (
    "__init__.py audit.py __main__.py reproduce.py ../tests/test_field_integrity.py "
    "../recorder/recording.py ../recorder/bridge.py ../tracking/motion.py "
    "../tracking/attitude.py ../compass/features.py ../signal_match/features.py "
    "../field_eval/score.py ../magnetic_visits/field.py ../magnetic_visits/check_field.py"
).split()


def synthetic(name,seed=1,*,delay=0,stride=1,shift_first=0,alternate=False,
              channels=("acc","gyro","magnetic"),origin=0):
    """Alter a local synthetic fixture in RAM, preserving recorder schema and metadata."""
    out = BytesIO()
    with ZipFile(sample(name,seed,alternate=alternate)) as src, ZipFile(out,"w") as dst:
        meta = json.loads(src.read("meta.json"))
        for key,stats in meta["channels"].items():
            member = key+".csv"
            header,*lines = src.read(member).decode("utf8").splitlines()
            if key in channels:
                lines = lines[::stride]
                times = []
                for i,line in enumerate(lines):
                    measured,_,payload = line.split(",",2)
                    t = int(measured)+origin
                    recv = t+delay+(shift_first if key=="acc" and i==0 else 0)
                    lines[i] = f"{t},{recv},{payload}"
                    times.append(t)
                    meta["duration_ns"] = max(meta["duration_ns"],recv)
                stats.update(count=len(lines),last_ns=times[-1],
                             max_gap_ns=max((b-a for a,b in zip(times,times[1:])),default=0))
            dst.writestr(member,"\n".join([header,*lines])+"\n")
        dst.writestr("meta.json",json.dumps(meta))
    out.seek(0)
    return out


def timing(**kw):
    file = synthetic("example",**kw)
    raw = load_signals(file,include_magnetic=True)
    obs = encode({k:raw[k] for k in ("ACCE","GYRO","GNSS","PRES")},1.)
    _,ready = magnetic(obs["t"],raw["ACCE"],raw["MAGN"])
    result = inspect({"evaluate":[file]},magnetic=True)
    if int(obs["valid"].sum())!=result["counts"]["receipt_imu_ticks"]:
        raise ValueError("Encoder grid mismatch")
    return dict(legacy_imu=int(obs["valid"].sum()),legacy_magnetic=int(ready.sum()),
                integrity=result)


def duplicate(seed=1, **kw):
    a,b = synthetic("a"),synthetic("b",seed,**kw)
    stub = SimpleNamespace(node_names=("start",), reference=lambda node,t: (t,0.,0.,0))
    seen = (set(),set())
    field.open_session(a,stub,{1:"start"},False,seen)
    try:
        field.open_session(b,stub,{1:"start"},False,seen)
        accepted = True
    except field.field.InputError:
        accepted = False
    report = inspect({"reference":[a],"evaluate":[b]},magnetic=True)
    return dict(legacy_accepted=accepted,accepted=report["accepted"],reasons=report["reasons"])


def report():
    return dict(synthetic_only=True,
                timing=dict(clean=timing(),delayed=timing(delay=490_000_000),
                            low_rate=timing(stride=5),magnetic_only_delay=timing(
                                delay=490_000_000,channels=("magnetic",))),
                duplicate=dict(independent=duplicate(seed=2),renamed=duplicate(),
                               changed_receipt=duplicate(shift_first=1_000_000),
                               changed_origin=duplicate(origin=1_000_000,alternate=True)),
                source={s:sha256((HERE/s).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                        for s in SOURCES})


if __name__=="__main__":
    data = report()
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text("utf8"))!=data:
            raise SystemExit("저장된 합성 집계 또는 소스 지문이 다릅니다.")
    else:
        with OUTPUT.open("x",encoding="utf8",newline="\n") as out:
            json.dump(data,out,allow_nan=False,indent=2)
            out.write("\n")
    print("합성 기록 검증 완료")
