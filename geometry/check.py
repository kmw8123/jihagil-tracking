"""Synthetic geometry diagnostics. Uses no real coordinates or trajectories."""
from io import BytesIO
from unittest.mock import patch
import struct
import tempfile
from pathlib import Path
import zipfile

import numpy as np
from .audit import ALLOWED, MAPS, MATLAB, FLOORS, Calibration, _residuals, _dimensions, report


def check():
    source=BytesIO()
    with zipfile.ZipFile(source,"w") as z:
        z.writestr(MAPS+"ZZ_README.txt","The floorplans are available only upon request.")
        z.writestr(MAPS+"Paatalo_BuildingReference.csv",
                   "X,Y,id\n0,0,1\n0,1,2\n1,0,3\n1,1,4\n")
        for floor in FLOORS:
            z.writestr(MATLAB+f"calib_paatalo{floor}.cal",
                       f"% Test file\npaatalo{floor}.png\n{floor}\n2025\n0\n0\n90\n1")
            z.writestr(f"unrelated/paatalo{floor}.png","ignored")
    frame=BytesIO()
    np.savez(frame,origin=np.array([0.,0.]),levels=np.asarray(FLOORS),height=3.0)
    source.seek(0)
    frame.seek(0)
    read=zipfile.ZipFile.read
    calls=set()
    def guard(z,name,*a,**kw):
        if z.fp is source:
            assert name in ALLOWED
            calls.add(name)
        return read(z,name,*a,**kw)
    with patch.object(zipfile.ZipFile,"read",guard):
        info=report(source,frame)
    assert calls==ALLOWED and info["available_in_calibration_dirs"]==[]
    assert info["missing_in_calibration_dirs"]==list(FLOORS) and not info["geometry_exported"]
    assert info["request_only_notice"] and info["centre_span_m"]==0
    c=Calibration("test.png",2,(0.,0.),90.,1.)
    uv=np.array([[0,0],[10,0],[0,10],[10,10]],dtype=float)
    xy=np.array([[-5,-5],[-5,5],[5,-5],[5,5]],dtype=float)
    with tempfile.TemporaryDirectory(prefix="local-map-check-") as d:
        path=Path(d)/c.filename
        path.write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"+struct.pack(">II",11,11))
        size=_dimensions(path)
    pairs=_residuals(uv,xy,size,c)
    assert pairs["as_written"]["max_m"]==0 and pairs["opposite"]["max_m"]>10
    for bad in (uv[:3],uv+20,np.zeros_like(uv)):
        try:
            _residuals(bad,xy,size,c)
        except ValueError:
            continue
        raise AssertionError("Expected invalid controls to be rejected")
    print("Allowlist, missing-source and rotation diagnostics passed")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    check()
