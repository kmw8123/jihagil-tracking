"""Rebuild the local matched manifest and aggregate card. Never uploads raw IDs or positions."""
from pathlib import Path
import json
from indoor24.ingest import CACHE,HERE,split,refs,sha,dump
from indoor_geometry import MAPS, MAP_SHA256
URL="https://www.kaggle.com/api/v1/datasets/download/rafaelcartenet/indoor-location-navigation-scaled-geojson"

def maps():
    if not MAPS.exists():
        import requests
        MAPS.parent.mkdir(exist_ok=True,parents=True)
        tmp=MAPS.with_suffix('.partial')
        with requests.get(URL,stream=True,timeout=180) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024**2):f.write(chunk)
        if sha(tmp)!=MAP_SHA256:raise ValueError("Recheck map source")
        tmp.replace(MAPS)
    if sha(MAPS)!=MAP_SHA256:raise ValueError('Unexpected map version')

def counts(rows):
    return dict(files=len(rows),buildings=len({x['site'] for x in rows}),
             levels=len({(x['site'],x['floor']) for x in rows}),
             underground=sum(x['level']<0 for x in rows),
             hours=round(sum(x['duration'] for x in rows)/3600,6),
             markers=sum(x['marks'] for x in rows),
             after_start=sum(x['marks']-1 for x in rows),
             at_least_three=sum(x['marks']>=3 for x in rows))

def main():
    maps()
    meta=json.loads((CACHE/'index.json').read_text())
    source=refs()
    bysite=split(source)
    assert len(meta)==len({x['sha'] for x in meta})==10877
    assert len({x['key'] for x in meta})==len(source)
    usable=[x for x in meta if x['acc'] and x['gyro'] and x['same_labels']]
    assert all(x['part']==bysite[x['site']] for x in meta)
    assert all(x['part']=='train' for x in meta if not (x['acc'] and x['gyro'] and x['same_labels']))
    assert len(usable)==10472
    parts={}
    for p in ('train','validation','test'):
        group=[x for x in usable if x['part']==p]
        files={f.stem for f in (CACHE/'records'/p).glob("*.npz")}
        assert files=={x['key'] for x in meta if x['part']==p}
        parts[p]=counts(group)
    dump(CACHE/'usable.json',usable)
    report=dict(original=len(meta),excluded=len(meta)-len(usable),usable=counts(usable),
          parts=parts,maps_sha256=sha(MAPS),unique_file_hashes=len({x["sha"] for x in usable}))
    dump(HERE/'matched.json',report)
    print(report)

if __name__=='__main__':main()
