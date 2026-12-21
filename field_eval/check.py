"""Synthetic ZIP and local-map integration checks. Never use field recordings here."""
import argparse
import io
import contextlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from recorder.recording import HEADERS
from stationmap import load_station
from . import score
from .__main__ import main


def synthetic(session="A", *, alternate=False, missing=False, empty=False):
    rows={k:[] for k in HEADERS}
    if not missing:
        for i in range(301):
            t=i*20_000_000
            if not 115<=i<=210:
                rows["acc"].append([t,t,0,0,9.81,3])
                rows["gyro"].append([t,t,0,0,0,3])
            if i%5==0:
                rows["baro"].append([t,t,101325,3])
    # Before the first estimate, valid, gap, valid, beyond the last sensor.
    rows["labels"]=[[t*1_000_000, 1 if not alternate or i==0 else 2, "waypoint"]
                    for i,t in enumerate((1000,1200,2000,3500,5000,8500))]
    if empty:
        rows["labels"] = rows["labels"][:1]
    rows["modes"]=[[0,"hand","walk"],[3000000000,"pocket","run"]]
    if alternate:
        rows["modes"]=[[0,"other","still"]]
    m=dict(schema="jihagil.recorder.v1",session=session,clock="elapsedRealtimeNanos_relative",
           complete=True,duration_ns=9_000_000_000,stop="user",channels={})
    out=io.BytesIO()
    with ZipFile(out,"w",compression=ZIP_DEFLATED) as z:
        for key,head in HEADERS.items():
            data=rows[key]
            lines=[",".join(map(str,row)) for row in [head,*data]]
            z.writestr(key+".csv","\n".join(lines)+"\n")
            m["channels"][key]={"count":len(data),"last_ns":data[-1][0] if data else -1,
                                "rejected":0,"max_gap_ns":0}
        z.writestr("meta.json",json.dumps(m))
    out.seek(0)
    return out


def reject(fn):
    try:
        fn()
    except score.InputError:
        return
    raise AssertionError("Bad input accepted")


def check(app_root):
    station=load_station(app_root,"gangnam")
    model=score.load_model()
    nodes={1:"exit-1",2:"exit-2"}
    predict=score._predict
    read_labels=score.reference_only
    history=[]
    called=[]
    def observe(signals,start,geo,model,tracker):
        assert set(signals)=={"ACCE","GYRO","PRES","GNSS"}
        assert start.shape==(4,) and start[0]==1
        t,p=predict(signals,start,geo,model,tracker)
        history.append((t.copy(),p.copy()))
        called.append("predict")
        return t,p
    def observe_labels(file):
        called.append("score")
        return read_labels(file)
    def grade(files,lookup=nodes,survey=False):
        return score.aggregate(files,station,lookup,survey=survey,model=model)
    with patch.object(score,"_predict",observe),patch.object(score,"reference_only",observe_labels):
        one=grade([synthetic()])
        two=grade([synthetic(alternate=True)])
    assert called==["predict","score","predict","score"]
    for a,b in zip(*history):
        np.testing.assert_array_equal(a,b)
    assert one["tracking"]["references"]==5 and one["tracking"]["no_fix"]==3
    assert one["tracking"]["joint"]==2 and two["tracking"]["joint"]==0
    assert one["hold_start"]["joint"]==5
    assert one["by_carry_motion"]["pocket/run"]["references"]==3
    assert one["reference_type"]=="map_node"
    assert two["tracking"]["references"]==5
    # Same inputs again, now WGS84 values in memory exercise survey parsing.
    # These are synthetic substitutes and do not constitute measured truth.
    _,lat,lon,level=station.reference("exit-1")
    survey={1:dict(latitude=float(lat),longitude=float(lon),level=int(level))}
    geo=grade([synthetic()],survey,True)
    assert geo["reference_type"]=="survey_wgs84"
    assert geo["tracking"]==one["tracking"]
    survey[2]=dict(survey[1],level=-1)
    wrong=grade([synthetic(alternate=True)],survey,True)["tracking"]
    assert wrong["horizontal_5m_pct"]==40 and wrong["joint"]==0 and wrong["level_changes"]==1
    missing=grade([synthetic(missing=True)])["tracking"]
    assert missing["references"]==missing["no_fix"]==5 and missing["median_m"] is None
    multi=grade([synthetic(),synthetic("B",missing=True)])
    assert multi["sessions"]==2 and multi["tracking"]["references"]==10
    assert multi["tracking"]["no_fix"]==8
    reject(lambda:grade([synthetic(),synthetic()]))
    reject(lambda:grade([synthetic(empty=True)]))
    reject(lambda:grade([synthetic(alternate=True)],{1:"exit-1"}))
    reject(lambda:grade([synthetic()],{1:"missing-node"}))
    reject(lambda:grade([synthetic()],{1:dict(survey[1],latitude=float(lon))},True))
    print("Synthetic replay, outage accounting, label isolation and survey-mode checks passed")

    with tempfile.TemporaryDirectory(prefix="jihagil-check-") as tmp:
        table=Path(tmp)/"local.json"
        recording=Path(tmp)/"synthetic.zip"
        table.write_text(json.dumps(dict(station="gangnam",points=nodes)),encoding="utf8")
        recording.write_bytes(synthetic().getvalue())
        args=["--app",str(app_root),"--station","gangnam","--node-map",str(table),str(recording)]
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            assert main(args)==0
        assert json.loads(out.getvalue())==one
        extra=io.StringIO()
        with contextlib.redirect_stdout(extra):
            assert main([*args,"--tracker","hybrid"])==0
        alt=json.loads(extra.getvalue())
        assert alt["tracker"]=="hybrid" and alt["tracking"]["references"]==5 and alt["tracking"]["no_fix"]==3
        assert not any(s in out.getvalue() for s in ("exit-1","latitude","longitude",str(recording)))
        table.write_text('{"station":"gangnam","points":{"1":"exit-1","1":"exit-2"}}',encoding="utf8")
        reject(lambda:score.read_table(table,"gangnam"))
        reject(lambda:score.read_table(table,"ddp"))
        table.write_text(json.dumps(dict(station="ddp",points=nodes)),encoding="utf8")
        out=io.StringIO()
        with contextlib.redirect_stderr(out):
            assert main(args)==2
        assert str(recording) not in out.getvalue()
    print("CLI checks passed. Synthetic inputs only, no field accuracy result.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("app_root",type=Path)
    check(parser.parse_args().app_root)
