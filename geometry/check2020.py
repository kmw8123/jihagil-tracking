"""Cross-check a private blueprint against source pixels and training checkpoints."""
import argparse
import io
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .blueprint2020 import CSV,FILES,FLOORS,_controls,_mask,_read,_registration,_xy


def check(archive,cache):
    train=cache/"train"
    rows=[]
    for path in sorted(train.glob("train-[0-9][0-9][0-9].npz")):
        with np.load(path,allow_pickle=False) as f:
            rows.append(f["POSI"])
    samples=np.vstack(rows)
    with np.load(cache/"blueprint.npz",allow_pickle=False) as data:
        origin=data["origin"]
        assert np.array_equal(rows[0][0,1:3],origin)
        xyz,restricted=data["xyz"],data["train_supported_xyz"]
        assert np.array_equal(data["levels"],FLOORS)
        assert np.array_equal(np.unique(xyz[:,2]),FLOORS)
        assert np.array_equal(np.unique(restricted[:,2]),FLOORS)
        assert np.all(cKDTree(xyz).query(restricted)[0]==0)
    distances=[]
    with zipfile.ZipFile(archive) as z:
        controls=np.genfromtxt(io.BytesIO(_read(z,CSV)),delimiter=",",skip_header=1)
        target=_xy(controls[controls[:,0].argsort()],origin)
        for i in FLOORS:
            with Image.open(io.BytesIO(_read(z,FILES[i]))) as image:
                rgba=np.asarray(image)
                uv=_controls(rgba)
                fit,_=_registration(uv,target)
                mask=_mask(image,rgba)
            try:
                _registration(uv[::-1],target)
            except ValueError:
                pass
            else:
                raise AssertionError("Wrong ID ordering accepted")
            cloud=xyz[xyz[:,2]==i,:2]
            # Project every exported point back to the raw image. There may
            # be no synthetic fills, border dilation, extrapolations or holes.
            pixels=(cloud-fit[2])@np.linalg.inv(fit[:2])
            q=np.rint(pixels).astype(int)
            assert abs(pixels-q).max()<1e-6
            assert np.array_equal(q[:,::-1],np.argwhere(mask[::4,::4])*4)
            train_xy=_xy(samples[samples[:,3]==i],origin)
            d=cKDTree(cloud).query(train_xy)[0]
            print(f"floor={i} train={len(d)} unique={len(np.unique(train_xy,axis=0))}"
                  f" within_50cm={(d<=.5).sum()} unique_beyond_1m={len(np.unique(train_xy[d>1],axis=0))}")
            distances.extend(d)
    print("Training checkpoint distance to static support in metres (median, p90, max)",
          np.round(np.percentile(distances,[50,90,100]),3))
    print("Origin, ID order rejection, subset and exact raster round-trip checks passed")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("cache",type=Path)
    args=p.parse_args()
    check(args.archive,args.cache)
