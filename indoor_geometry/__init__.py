"""Read static polygon geometry only. Pickle opcodes are inspected, never executed."""
from pathlib import Path
import os,struct,pickletools,zipfile
from functools import lru_cache
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT.parent/'station-guide/research/tracking-95-cache/indoor'
MAPS=Path(os.environ.get('JIHAGIL_INDOOR_MAPS',DEFAULT/'maps.zip'))
MAP_SHA256='f577ef4406b3c91a2221e9d1c9037f421f148ea214c916ae77ee063019ce7862'
CAP=2_000_000

def extract(blob):
    if len(blob)>CAP:raise ValueError('Oversized geometry')
    data=[]
    for op,arg,_ in pickletools.genops(blob):
        if op.name in ('BINBYTES','SHORT_BINBYTES') and arg[:5] in (
                b'\x01\x06\x00\x00\x00',b'\x01\x03\x00\x00\x00'):
            data.append(arg)
    if len(data)!=1:raise ValueError('Expected a single 2D WKB polygon payload')
    return data[0]

def decode(payload):
    """Subset of little-endian 2-D WKB, with finite coordinates and strict bounds."""
    if len(payload)>CAP:raise ValueError('Oversized WKB')
    at=0
    def number():
        nonlocal at
        if at+4>len(payload):raise ValueError('Truncated integer')
        n=struct.unpack_from('<I',payload,at)[0];at+=4
        if n>len(payload):raise ValueError('Bad count')
        return n
    def header():
        nonlocal at
        if payload[at:at+1]!=b'\x01':raise ValueError('Only little-endian WKB supported')
        at+=1
        return number()
    def rings():
        nonlocal at
        poly=[]
        for _ in range(number()):
            n=number()
            if n<4 or at+16*n>len(payload):raise ValueError('Malformed ring')
            a=np.frombuffer(payload,dtype='<f8',count=2*n,offset=at).reshape(-1,2)
            at+=16*n
            if not np.isfinite(a).all() or abs(a).max()>1e5 or not np.array_equal(a[0],a[-1]):
                raise ValueError('Invalid ring')
            poly.append(a)
        return poly
    typ=header()
    if typ==3:polys=[rings()]
    elif typ==6:
        polys=[]
        for _ in range(number()):
            if header()!=3:raise ValueError('Expected Polygon')
            polys.append(rings())
    else:raise ValueError('Unsupported WKB geometry')
    if at!=len(payload) or not any(polys):raise ValueError('Unexpected WKB payload')
    return polys

def read(site,floorNo,archive=MAPS):
    if any('/' in str(v) or '\\' in str(v) or str(v) in ('','.','..') for v in [site,floorNo]):
        raise ValueError('Invalid key')
    name=f'scaled_geojson/{site}/{floorNo}/shapely_geometry.pkl'
    with zipfile.ZipFile(archive) as z:
        info=z.getinfo(name)
        if info.file_size>CAP:raise ValueError('Oversized ZIP entry')
        return decode(extract(z.read(info)))

def raster(polys,step):
    """Even-odd scanline fill at metric grid nodes. Holes remain false."""
    if step not in (.5,1.):raise ValueError('Supported pitch: 0.5 or 1 metre')
    all_points=np.vstack([r for poly in polys for r in poly])
    origin=np.floor(all_points.min(0)/step)*step-step
    shape=np.ceil((all_points.max(0)-origin)/step).astype(int)+2
    if int(shape[0])*int(shape[1])>12_000_000:raise ValueError('Oversized grid')
    grid=np.zeros(shape,np.uint8)
    # Polygon shells, holes and disjoint islands follow even-odd parity.
    a=np.vstack([r[:-1] for poly in polys for r in poly])
    b=np.vstack([r[1:] for poly in polys for r in poly])
    a,b=(a-origin)/step,(b-origin)/step
    lower=np.ceil(np.minimum(a[:,1],b[:,1])).astype(int)
    upper=np.ceil(np.maximum(a[:,1],b[:,1])).astype(int)
    counts=upper-lower
    n=int(counts.sum())
    if n>4_000_000:raise ValueError('Excessive number of intersections')
    edge=np.repeat(np.arange(len(a)),counts)
    y=np.arange(n)+lower[edge]-(np.cumsum(counts)-counts)[edge]
    v=b[edge]-a[edge]
    x=np.ceil(a[edge,0]+(y-a[edge,1])*v[:,0]/v[:,1]).astype(int)
    np.bitwise_xor.at(grid,(x,y),1)
    np.bitwise_xor.accumulate(grid,axis=0,out=grid)
    grid=grid.view(np.bool_)
    grid.flags.writeable=False
    return grid,tuple(map(float,origin))

@lru_cache(maxsize=12)
def load_grid(site,floorNo,step=.5,archive=MAPS):
    """Return (read-only bool[ix,iy], (x0,y0)) in metres. Use as soft support only."""
    return raster(read(site,floorNo,archive),step)
