"""IPIN 2020 static floor support from the five official colour-coded PNGs.
No validation, scoring, results drawings or imputed walks. Local cache only.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, distance_transform_edt, label
from scipy.spatial import cKDTree

BASE="2020_IPIN_Competition_Track03/02-Supplementary_Materials/Calibration Floormaps - Raster/"
FLOORS=tuple(range(1,6))
CSV="lib_CalibrationPoints.csv"
FILES={i:f"lib_floor{i:02d}_marks.png" for i in FLOORS}
ALLOWED={BASE+CSV,*(BASE+n for n in FILES.values())}
EXPECTED_MARKERS=np.arange(99991,99999)


def _read(z,name):
    if BASE+name not in ALLOWED or z.namelist().count(BASE+name)!=1:
        raise ValueError("Unrecognized or missing official floorplan asset")
    return z.read(BASE+name)


def _xy(rows,origin):
    return (rows[:,[2,1]]-origin[::-1])*[111320*np.cos(np.deg2rad(origin[0])),111320]


def _controls(rgba):
    # All five drawings have the same eight labelled round black control marks.
    # Use the centres of their solid cores. Text, wall ink and grid lines are thin.
    dark=(rgba[:,:,:3].max(axis=2)<96)&(rgba[:,:,3]==255)
    core=distance_transform_edt(dark)>4
    blobs,count=label(core,structure=np.ones((3,3),dtype=np.uint8))
    areas=np.bincount(blobs.ravel())[1:]
    if count!=8 or areas.min()<20 or areas.max()>55:
        raise ValueError("Unexpected calibration marker pattern")
    p=np.asarray(center_of_mass(core,blobs,np.arange(1,9)))[:,::-1]
    s=p[p[:,1].argsort()]
    top,mid,bottom=s[:3],s[3:5],s[5:]
    # ID order as printed on the official PNG: top L→R, bottom R→L, inner L→R.
    return np.vstack((top[top[:,0].argsort()],bottom[bottom[:,0].argsort()[::-1]],
                      mid[mid[:,0].argsort()]))


def _registration(uv,target):
    a=np.c_[uv,np.ones(len(uv))]
    fit=np.linalg.lstsq(a,target,rcond=None)[0]
    residual=np.linalg.norm(a@fit-target,axis=1)
    omitted=[]
    for i in range(len(uv)):
        use=np.arange(len(uv))!=i
        transform=np.linalg.lstsq(a[use],target[use],rcond=None)[0]
        omitted.append(np.linalg.norm(a[i]@transform-target[i]))
    scale=np.linalg.svd(fit[:2],compute_uv=False)
    # Reject sign/axis swaps, near-singular fits and wrong marker ordering.
    if (not np.isfinite(fit).all() or np.linalg.det(fit[:2])>=0 or scale[-1]<.08
            or scale[0]>.12 or scale[0]/scale[1]>1.02 or max(omitted)>.5 or residual.max()>.25):
        raise ValueError("Floorplan calibration failed")
    return fit,dict(control_max_m=round(float(residual.max()),4),
                    leave_one_out_max_m=round(float(max(omitted)),4),
                    grid_m=round(float(4*scale.mean()),4))


def _mask(image,rgba):
    # All five originals use one dominant non-neutral interior colour.
    # Keep only its exact pixels. Do not fill holes, reconnect walls or dilate.
    colors=image.getcolors(maxcolors=1<<20)
    count,color=max((n,c) for n,c in colors if c[3]==255 and max(c[:3])-min(c[:3])>24)
    if count<10000:
        raise ValueError("No trustworthy base fill")
    return np.all(rgba==color,axis=2)


def _floor(z,floor,target,training):
    with Image.open(BytesIO(_read(z,FILES[floor]))) as image:
        if image.mode!="RGBA" or image.size!=(1489,1104):
            raise ValueError("Expected the unmodified official PNGs")
        rgba=np.asarray(image)
        fit,details=_registration(_controls(rgba),target)
        mask=_mask(image,rgba)
    regions,n=label(mask)  # 4-connectivity. Door arcs and other ink can split a room.
    y,x=np.nonzero(mask)
    grid=(y%4==0)&(x%4==0)
    pixels=np.column_stack((x,y))
    dense=pixels@fit[:2]+fit[2]
    pts=dense[grid]
    support=np.c_[pts,np.full(len(pts),floor)]
    # Static support above is independent of training checkpoints apart from
    # the common coordinate origin. Training support is a separate subset.
    projected=np.rint((training-fit[2])@np.linalg.inv(fit[:2])).astype(int)
    ok=((projected>=0)&(projected<np.asarray(mask.shape[::-1]))).all(1)
    u,v=projected[ok].T
    matched=regions[v,u]
    keep_ids=np.unique(matched[matched>0])
    keep=np.isin(regions[y[grid],x[grid]],keep_ids)
    if not len(keep_ids) or not keep.any():
        raise ValueError("No training cross-check for this floor")
    dist=cKDTree(dense).query(training)[0]
    details.update(fill_pixels=len(pixels),support_count=len(support),
                   supported_components=len(keep_ids),train_supported_count=int(keep.sum()),
                   train_rows=len(training),within_10cm=int((dist<=.1).sum()),
                   max_distance_to_fill_m=round(float(dist.max()),3))
    return support,support[keep],details


def build(archive,cache):
    cache=Path(cache).resolve(strict=True)
    if cache.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use a private cache outside the source repository")
    training_dir=(cache/"train").resolve(strict=True)
    files=sorted(training_dir.glob("train-[0-9][0-9][0-9].npz"))
    if not files or files[0].name!="train-000.npz":
        raise ValueError("Missing training frame")
    values=[]
    for file in files:
        with np.load(file,allow_pickle=False) as data:
            values.append(data["POSI"])
    rows=np.vstack(values)
    if (rows.shape[1]!=4 or not np.isfinite(rows).all()
            or not np.array_equal(np.unique(rows[:,3]),FLOORS)):
        raise ValueError("Invalid training checkpoint structure")
    origin=values[0][0,1:3].astype(float)
    details={}
    all_points,observed=[],[]
    with zipfile.ZipFile(archive) as z:
        controls=np.genfromtxt(BytesIO(_read(z,CSV)),delimiter=",",skip_header=1)
        controls=controls[controls[:,0].argsort()]
        if controls.shape!=(8,3) or not np.array_equal(controls[:,0],EXPECTED_MARKERS):
            raise ValueError("Unexpected control CSV")
        target=_xy(controls,origin)
        for floor in FLOORS:
            train_xy=_xy(rows[rows[:,3]==floor],origin)
            support,known,stats=_floor(z,floor,target,train_xy)
            all_points.append(support)
            observed.append(known)
            details[floor]=stats
    out=cache/"blueprint.npz"
    if out.is_symlink():
        raise ValueError("Use a local regular file for the blueprint")
    xyz=np.vstack(all_points)
    train_supported=np.vstack(observed)
    # Third coordinate is the floor ID, NOT height in metres.
    np.savez_compressed(out,xyz=xyz,origin=origin,train_supported_xyz=train_supported,
                        levels=np.asarray(FLOORS))
    with np.load(out,allow_pickle=False) as verify:
        for key,value in (("xyz",xyz),("origin",origin),("train_supported_xyz",train_supported)):
            if not np.array_equal(value,verify[key]):
                raise ValueError("Failed to verify local blueprint")
    return dict(floors=details,training_files=len(files),xyz_rows=len(xyz),
                train_supported_xyz_rows=len(train_supported),file_size=out.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Build a private, floor-tagged static geometry cache")
    parser.add_argument("archive",type=Path)
    parser.add_argument("cache",type=Path,help="Private 2020 cache containing train/train-000.npz")
    args=parser.parse_args()
    print(json.dumps(build(args.archive,args.cache),allow_nan=False,indent=2))
