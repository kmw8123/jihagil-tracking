"""Read only allowlisted official map material. Never decode trials or evaluation files."""
from dataclasses import dataclass
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

BASE = "2025_IPIN_Competition_Track03/02 Supplementary Materials/"
MAPS = BASE+"01 - Calibration Floormaps/"
MATLAB = BASE+"03 - Files for Matlab Tools/Calibration Maps/"
FLOORS = (2,3,4,5,6)
ALLOWED = {MAPS+"ZZ_README.txt", MAPS+"Paatalo_BuildingReference.csv",
           *(MATLAB+f"calib_paatalo{i}.cal" for i in FLOORS)}


@dataclass(frozen=True)
class Calibration:
    filename: str
    floor: int
    centre_ll: tuple
    angle_deg: float
    metres_per_px: float


def _read(z, name):
    if name not in ALLOWED or z.namelist().count(name) != 1:
        raise ValueError("Unexpected or missing calibration member")
    if z.getinfo(name).file_size > 131072:
        raise ValueError("Unexpected metadata size")
    return z.read(name).decode("utf-8-sig")


def _parse(content, floor):
    row=[v.strip() for v in content.splitlines() if v.strip() and not v.lstrip().startswith("%")]
    if len(row)!=7 or row[:3] != [f"paatalo{floor}.png",str(floor),"2025"]:
        raise ValueError("Unexpected bitmap, floor or building ID")
    lat,lon,angle,scale=map(float,row[3:])
    if not (abs(lat)<90 and abs(lon)<=180 and abs(angle)<=360 and 0<scale<100):
        raise ValueError("Invalid coordinate frame")
    return Calibration(row[0],floor,(lat,lon),angle,scale)


def load_bundle(source):
    with zipfile.ZipFile(source) as z:
        notes=_read(z,MAPS+"ZZ_README.txt")
        reference=_read(z,MAPS+"Paatalo_BuildingReference.csv")
        if reference.splitlines()[0].strip()!="X,Y,id":
            raise ValueError("Unexpected reference schema")
        ref=np.genfromtxt(io.StringIO(reference),delimiter=",",skip_header=1,ndmin=2)
        if (ref.shape[1]!=3 or len(ref)<4 or not np.isfinite(ref).all()
                or len(np.unique(ref[:,2]))!=len(ref) or np.any(ref[:,2]!=ref[:,2].astype(int))):
            raise ValueError("Expected distinct integer reference IDs")
        cal=[_parse(_read(z,MATLAB+f"calib_paatalo{i}.cal"),i) for i in FLOORS]
        # Read metadata only inside the two calibration directories. A matching
        # name elsewhere (e.g. visualizations) must never stand in for a base map.
        names=set(z.namelist())
        found=[item.floor for item in cal if any(d+item.filename in names for d in (MAPS,MATLAB))]
        request_only="floorplans are available only upon request" in notes.lower()
    return cal, ref, found, request_only


def _xy(ll, origin):
    # Same local tangent approximation as tracking.train.xy.
    return (np.asarray(ll)[:,::-1]-origin[::-1])*[111320*np.cos(np.deg2rad(origin[0])),111320]


def _training_frame(path):
    # NPZ members are lazy. Do not access the training points or any labels.
    with np.load(path,allow_pickle=False) as a:
        origin=a["origin"].astype(float)
        levels=a["levels"]
        height=float(a["height"].item())
        heights=a["heights"].astype(float) if "heights" in a.files else levels*height
    if (not np.array_equal(levels,FLOORS) or origin.shape!=(2,) or not np.isfinite(origin).all()
            or not np.isfinite(heights).all() or not np.all(np.diff(heights)>0)):
        raise ValueError("Unexpected map frame")
    return origin


def _dimensions(path):
    # Presence and frame size only. No raster contents are copied or published.
    with Path(path).open("rb") as f:
        header=f.read(24)
    if header[:16]!=b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or len(header)!=24:
        raise ValueError("Expected an original PNG header")
    size=np.asarray(struct.unpack(">II",header[16:]),dtype=float)
    if not np.all(size>0):
        raise ValueError("Empty image dimension")
    return size


def _residuals(pixels, control_xy, size, calibration):
    if (len(pixels)<4 or pixels.shape!=control_xy.shape or pixels.shape[1]!=2
            or not np.isfinite(pixels).all() or not (pixels>=0).all() or not (pixels<size).all()
            or np.linalg.matrix_rank(pixels-pixels.mean(0))!=2):
        raise ValueError("At least four non-collinear, valid pixel ties are required")
    # Zero-based pixel centres. Compare the two rotations without fitting any
    # translation, scale or offset, and never choose a winner automatically.
    uv = (pixels-(size-1)/2)*[1,-1]*calibration.metres_per_px
    out={}
    for sign,key in ((1,"as_written"),(-1,"opposite")):
        a=np.deg2rad(sign*calibration.angle_deg)
        c,s=np.cos(a),np.sin(a)
        residual=np.linalg.norm(uv@np.array([[c,s],[-s,c]])-control_xy,axis=1)
        out[key]=dict(count=len(pixels),rms_m=round(float(np.mean(residual**2)**.5),3),
                      max_m=round(float(residual.max()),3))
    return out


def _compare(cal, ref, bitmap_dir, ties_path, origin):
    # CSV supplies an X,Y,id table without any pixel correspondence. The
    # caller must independently verify CRS, axis order and ID signatures.
    data=json.loads(Path(ties_path).read_text(encoding="utf-8"))
    if data.get("confirmed_reference_axes")!="X=longitude,Y=latitude,WGS84":
        raise ValueError("Confirm the source coordinate conventions before comparison")
    id_to_ll={int(k):[y,x] for x,y,k in ref}
    out={}
    for item in cal:
        entries=data["floors"].get(str(item.floor))
        if entries is None:
            continue
        size=_dimensions(Path(bitmap_dir)/item.filename)
        ids=[e["id"] for e in entries]
        if (not all(type(i) is int and i in id_to_ll for i in ids) or len(set(ids))!=len(ids)):
            raise ValueError("Invalid reference IDs")
        pixels=np.asarray([[e["u"],e["v"]] for e in entries],dtype=float)
        if len(np.unique(pixels,axis=0))!=len(ids):
            raise ValueError("Duplicate pixel ties")
        offsets=_xy([id_to_ll[k] for k in ids],origin)-_xy([item.centre_ll],origin)
        out[item.floor]=_residuals(pixels,offsets,size,item)
    if not out:
        raise ValueError("No usable floor controls")
    return out


def report(source, training_map, *, bitmap_dir=None, ties=None):
    cal,ref,found,restricted=load_bundle(source)
    origin=_training_frame(training_map)
    centres=_xy([c.centre_ll for c in cal],origin)
    spread=np.linalg.norm(centres[:,None]-centres[None,:],axis=-1).max()
    axes={"X_lon_Y_lat":ref[:,[1,0]],"X_lat_Y_lon":ref[:,:2]}
    offsets={k:round(float(np.linalg.norm(_xy(arr,origin).mean(0)-centres.mean(0))),2)
             for k,arr in axes.items()}
    details=dict(calibrations=len(cal),building_controls=len(ref),available_in_calibration_dirs=found,
                 missing_in_calibration_dirs=[k for k in FLOORS if k not in found],
                 request_only_notice=restricted,centre_span_m=round(float(spread),3),
                 reference_centroid_offset_by_assumed_axis_m=offsets,
                 geometry_exported=False)
    if bitmap_dir is not None:
        details["external_png_headers"]=[c.floor for c in cal if (Path(bitmap_dir)/c.filename).is_file()
                                        and _dimensions(Path(bitmap_dir)/c.filename).size==2]
    if ties is not None:
        if bitmap_dir is None:
            raise ValueError("Provide the original map folder as well as reference pixels")
        details["rotation_diagnostic_only"]=_compare(cal,ref,bitmap_dir,ties,origin)
    return details
