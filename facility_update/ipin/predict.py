"""Map annotations and cold-building replay. Never query test position labels."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image

from unseen_site import source as src, static_map as sm
from .update import locate

HERE = Path(__file__).resolve().parent
ARMS = ('learned_static','stairs','with_shafts')
check = src.check


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def pins():
    locked = read(src.HERE/'freeze_v3.json')
    check(all(sha(src.HERE/k)==h for k,h in locked.items()),'Unseen site release changed')
    fit = read(src.HERE/'fit.json')
    check(fit['train']==src.TRAIN and fit['val']==src.VAL and
          src.EVAL=={'CAR':3,'UJITI':2,'UJIUB':4}, 'Split changed')
    return {k:sha(HERE/k) for k in ('MAP.md','pixels.json','PLAN.md','update.py','predict.py',
                 'score.py','../../unseen_site/freeze_v3.json','../../unseen_site/sealed.json',
                 '../../unseen_site/report.json')}


def geometry():
    data = read(HERE/'pixels.json')
    meta, hashes = {}, {}
    with ZipFile(src.RAW/'heldout_sources'/(src.PACKAGE+'.zip')) as z:
        def raw(name):
            blob=z.read(src.PACKAGE+'/02-Supplementary_Materials/Maps/'+name)
            hashes[name]=sha256(blob).hexdigest()
            return blob
        for site in src.EVAL:
            text=raw('calib_mapa_'+site+'.cal').decode('latin1')
            rows=[x.split() for x in text.splitlines() if x.strip() and not x.startswith('%')]
            layers={}
            for name,f,_,_,_,_,scale in zip(*rows,strict=True):
                with Image.open(BytesIO(raw(name))) as image:
                    width,height=image.size
                nodes={}
                for key,(x,y) in data[site][f].items():
                    check(0<=x<width and 0<=y<height,'Marker outside public plan')
                    nodes[key]=complex(x-width/2,height/2-y)*float(scale)
                layers[int(f)]=nodes
            check(set(map(str,layers))==set(data[site]),'Extra or missing floor')
            meta[site]=layers
    return meta,hashes


def registered(layers, refs, include_shafts):
    check(set(layers)==set(refs),'Map levels changed')
    result={}
    for level,nodes in layers.items():
        origin,rot,_,_=refs[level]
        result[level]={k:origin+offset/rot for k,offset in nodes.items()
                       if include_shafts or not k.startswith('shaft_')}
    return result


def replay(site, f, index, layers, prefix):
    # Only the existing sensor-only view and accepted prior predictor outputs.
    w=src.view(site,f)
    check(set(w)==set('t x energy turn phase phi valid p start hasgyro'.split()),'Unexpected signal')
    filename=src.CACHE/('sealed-'+site+'-'+f.name)
    check(sha(filename)==index[filename.name],'Changed input trajectory')
    with np.load(filename,allow_pickle=False) as old:
        np.testing.assert_array_equal(old['t'],w['t'])
        raw=old['learned']
        expected=old['learned_static']
    d=sm.load_map(site,w['start'])
    obs=sm.observe(sm.observations(f,d[2]),w['t'])
    # Identical baseline with an empty inventory exercises the same fork.
    base,none=locate(w,raw,d,obs,{})
    np.testing.assert_array_equal(base,expected)
    check(not none.any(),'Empty inventory updated')
    tracks={ARMS[0]:base}
    events=None
    for arm in ARMS[1:]:
        marks=registered(layers,d[1],arm=='with_shafts')
        result,event=locate(w,raw,d,obs,marks)
        if events is not None:
            np.testing.assert_array_equal(event,events)
        events=event
        np.testing.assert_array_equal(result[:,2],base[:,2])
        first=np.flatnonzero(event)
        count=int(first[0]) if len(first) else len(result)
        np.testing.assert_array_equal(result[:count],base[:count])
        if prefix:
            n=len(result)//2
            early={k:(x if k=='start' or x.ndim==0 else x[:n+int(k=='p')]) for k,x in w.items()}
            head,flags=locate(early,raw[:n],d,obs[:n],marks)
            np.testing.assert_array_equal(head,result[:n])
            np.testing.assert_array_equal(flags,event[:n])
        tracks[arm]=result
    return w['t'],tracks,events,bool(np.isfinite(w['p']).any())


def collect(prefix=True):
    signature=pins()
    meta,maps=geometry()
    index=read(src.HERE/'sealed.json')['hashes']
    check(len(index)==sum(src.EVAL.values()),'Input count')
    data=[]
    summary={s:Counter(walks=0,with_pressure=0,updates=0,walks_updated=0) for s in src.EVAL}
    h=sha256()
    for site,f in src.files(src.EVAL):
        t,tracks,events,barometer=replay(site,f,index,meta[site],prefix)
        record=summary[site]
        record.update(walks=1,with_pressure=int(barometer),updates=int(events.sum()),
                      walks_updated=int(events.any()))
        for array in (t,events,*tracks.values()):
            h.update(np.ascontiguousarray(array).tobytes())
        data.append((site,f,t,tracks,events,barometer))
        print('Verified prediction',site,len(data),flush=True)
    check(pins()==signature and len(data)==9,'Changed scope')
    lock=dict(source=signature,public_maps=maps,cohort_prediction=h.hexdigest(),
              baseline_reproduced=True,sensors=summary)
    return lock,data


if __name__=='__main__':
    document,_=collect()
    src.save_json(HERE/'locked.json',document)
    print('Predictions fixed. No labels accessed.')
