"""Audit relative consistency of public diagram annotations only."""
from zipfile import ZipFile
import numpy as np

from .predict import geometry, registered, check, src, read, HERE
from tracking.train import xy


def assess():
    layers, hashes = geometry()
    check(read(HERE/'locked.json')['public_maps']==hashes,'Diagram inputs changed')
    groups={}
    with ZipFile(src.RAW/'heldout_sources'/(src.PACKAGE+'.zip')) as archive:
        for site,entries in layers.items():
            name=src.PACKAGE+'/02-Supplementary_Materials/Maps/calib_mapa_'+site+'.cal'
            text=archive.read(name).decode('latin1')
            rows=[x.split() for x in text.splitlines() if x.strip() and not x.startswith('%')]
            origin=None
            refs={}
            for _,f,_,lat,lon,rot,_ in zip(*rows,strict=True):
                ll=np.array([[0,float(lat),float(lon)]])
                if origin is None:
                    origin=ll[0,1:]
                centre=complex(*xy(ll,origin)[0])
                refs[int(f)]=(centre,np.exp(1j*np.radians(float(rot))),0,0)
            world=registered(entries,refs,True)
            pairs=[(k,abs(value-world[level-1][k])) for level,items in world.items()
                   for k,value in items.items() if k in world.get(level-1,{})]
            groups[site]={}
            for kind,prefix in [('stairs',False),('uncertain',True)]:
                d=[v for k,v in pairs if k.startswith('shaft_')==prefix]
                groups[site][kind]=dict(adjacent_pairs=len(d),
                    median_separation_m=round(float(np.median(d)),3) if d else None,
                    max_separation_m=round(float(max(d)),3) if d else None)
    return groups


if __name__=='__main__':
    result=assess()
    src.save_json(HERE/'alignment.json',result)
    print(result)
