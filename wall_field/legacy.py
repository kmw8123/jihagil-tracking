"""Read only whitelisted IPIN 2018/19 plans. True means possible interior, not permission."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from tracking.train import xy


ROOT=Path(__file__).resolve().parents[2]/'station-guide'/'research'/'tracking-95-cache'
PLANS={
    '2018':('Maps_Raster',('Atlantis_Light_R0.jpg','Calib_ATLANTIS.cal'),
            '6ffe212355f2be6b3d5e9bdc68493f5f0817b5f0ec6d27d120fdf6683ede169d'),
    '2019':('Floormaps_QGIS_Raster',('correspondences_map.csv','Floorplan_F00_markers.png',
             *(f'Floorplan_F0{i}_clean.{suffix}' for i in range(3) for suffix in ('pgw','png'))),
            'bf18fa49aabe24d2c5220fbd4a56c6a38494c552892e98fe8c10bdca6ab0b1c4'),
}


def _assets(year):
    folder,names,digest=PLANS[year]
    root=Path(os.environ.get('JIHAGIL_DATA',ROOT))
    if year=='2018':
        root=root/'heldout_sources'
    stem=year+'_IPIN_Competition_Track03'
    prefix=stem+'/02-Supplementary_Materials/'+folder+'/'
    with ZipFile(root/(stem+'.zip')) as z:
        if any(z.namelist().count(prefix+name)!=1 or z.getinfo(prefix+name).file_size>10_000_000
               for name in names):
            raise ValueError('Missing or unexpected drawing member')
        data={name:z.read(prefix+name) for name in sorted(names)}
    if sha256(b''.join(sha256(b).digest() for b in data.values())).hexdigest()!=digest:
        raise ValueError('Drawing SHA-256 mismatch')
    return data


def _decode(blob,shape,gray=False):
    mode=cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    a=cv2.imdecode(np.frombuffer(blob,dtype=np.uint8),mode)
    if a is None or a.shape[:2]!=shape:
        raise ValueError('Unexpected raster resolution')
    return a


def _interior(img,threshold,metres,max_area):
    # Do not bridge thin printed lines, even if a nearby training point is valid.
    white=cv2.inRange(img,(threshold,)*3,(255,)*3)
    if white[0,0]==0:
        raise ValueError('Unknown background')
    cv2.floodFill(white,None,(0,0),0,flags=4)
    _,labels,stats,_=cv2.connectedComponentsWithStats(white,connectivity=4)
    area=stats[:,cv2.CC_STAT_AREA]*(metres**2)
    keep=(area>=2.)&(area<=max_area)
    keep[0]=False
    return keep[labels]


def _center(center,shape,angle,metres):
    # XY is east and north in metres, image row increases southward.
    u,v=np.deg2rad(angle),np.array([(shape[1]-1)/2.,(shape[0]-1)/2.])
    axes=np.array([[np.cos(u),-np.sin(u)],[-np.sin(u),-np.cos(u)]])/metres
    return np.vstack((axes,v-center@axes))


def _atlantis(data,origin):
    fields=[s.split() for s in data['Calib_ATLANTIS.cal'].decode('ascii').splitlines()
            if s.strip() and not s.startswith('%')]
    filename='Atlantis_Light_R0.jpg'
    k=fields[0].index(filename)
    if int(fields[1][k])!=0:
        raise ValueError('Wrong floor')
    lat,lon,angle,metres=(float(s[k]) for s in fields[3:7])
    center=xy(np.array([[0.,lat,lon]]),origin)[0]
    if np.linalg.norm(center)>1500.:
        raise ValueError('Origin outside Atlantis')
    img=_decode(data[filename],(3735,2664))
    frame=_center(center,img.shape,angle,metres)
    return {0:(frame,_interior(img,240,metres,10000.))}


def _dots(clean,marked):
    # The five reference dots and their printed ID labels appear only in the marked copy.
    delta=cv2.absdiff(clean,marked)
    rows,cols=np.nonzero(delta>50)
    if not len(rows):
        raise ValueError('Missing registration marks')
    r,c=rows.min(),cols.min()
    mask=np.uint8(delta[r:rows.max()+1,c:cols.max()+1]>50)
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    pts=centers[(stats[:,4]>=12)&(stats[:,4]<=23)]+[c,r]
    if len(pts)!=5:
        raise ValueError('Expected five calibration dots')
    # Printed IDs 1..3 from top to bottom, then 4..5 from left to right.
    ordered=pts[pts[:,1].argsort()]
    return np.vstack((ordered[:3],ordered[3:][ordered[3:,0].argsort()]))


def _affine(points,uv):
    if points.shape!=(5,2) or uv.shape!=(5,2) or not np.isfinite([points,uv]).all():
        raise ValueError('Invalid controls')
    a=np.c_[points,np.ones(5)]
    frame=np.linalg.lstsq(a,uv,rcond=None)[0]
    scale=np.linalg.svd(frame[:2],compute_uv=False)
    if (np.linalg.det(frame[:2])>=0 or scale[1]<22. or scale[0]>23.
            or scale[0]/scale[1]>1.02 or np.linalg.norm(points,axis=1).max()>1500.):
        raise ValueError('Untrusted registration')
    errors=[]
    for i in range(5):
        others=np.arange(5)!=i
        fit=np.linalg.lstsq(a[others],uv[others],rcond=None)[0]
        errors.append(np.linalg.norm(a[i]@fit-uv[i])/scale[1])
    if max(errors)>.1:
        raise ValueError('Registration failed leave-one-out check')
    return frame,max(errors)


def _cnr_frame(data,origin):
    if len({data[f'Floorplan_F0{i}_clean.pgw'] for i in range(3)})!=1:
        raise ValueError('The floor plans no longer share a pixel grid')
    controls=np.loadtxt(BytesIO(data['correspondences_map.csv']),delimiter=',',skiprows=1)
    if not np.array_equal(controls[:,0],np.arange(1,6)) or (controls[:,3]!=0).any():
        raise ValueError('Unexpected CNR control IDs')
    points=xy(controls[:,[0,2,1]],origin)
    uv=_dots(*(_decode(data[f'Floorplan_F00_{key}.png'],(4681,6981),True)
               for key in ('clean','markers')))
    return _affine(points,uv)


def rasters(year,origin):
    """Map [east_m, north_m, 1] @ frame to [column, row]. No masks for ambiguous floors."""
    year=str(year)
    origin=np.asarray(origin,float)
    if year not in PLANS or origin.shape!=(2,) or not np.isfinite(origin).all():
        raise ValueError('Expected legacy site and [latitude, longitude] origin')
    data=_assets(year)
    if year=='2018':
        return _atlantis(data,origin)
    frame,_=_cnr_frame(data,origin)
    metres=1./np.sqrt(abs(np.linalg.det(frame[:2])))
    out={}
    for floor in (1,2):
        img=_decode(data[f'Floorplan_F0{floor}_clean.png'],(4681,6981))
        out[floor]=(frame.copy(),_interior(img,254,metres,500.))
        del img
    return out
