"""Prepare magnetic and anonymous RF inputs, development sessions only."""
import hashlib
import json
import os
import re
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from heldout_sources import ipin2018
from multifloor_heading.extract import PREFIX, PARTS
from tracking.source import LOCAL, ROOT

HERE = Path(__file__).parent
STORE = LOCAL / 'snapshots26'
YEARS = ('2018', *PREFIX)
# All public band frequencies, kept separate irrespective of whether seen in validation.
CHANNELS = [2412 + 5*i for i in range(13)] + [2484] + [
    5000+5*k for k in [36,40,44,48,52,56,60,64,*range(100,145,4),149,153,157,161,165]]
MATCH = re.compile(rb'^(MAGN|WIFI|BLE4);([^\r\n]+)',re.M)


def parse(blob, year):
    rows = {'MAGN':[], 'WIFI':[], 'BLE4':[]}
    for m in MATCH.finditer(blob):
        k = m[1].decode()
        x = m[2].rstrip(b';').split(b';')
        try:
            t = float(x[0])
            if k == 'MAGN':
                rows[k].append([t,float(x[1]),float(x[2]),float(x[3]),float(x[4])])
            elif k == 'WIFI':
                # Only receipt time, device scan time, channel frequency and RSS.
                freq = 0 if year=='2018' else int(x[-2])
                rss = float(x[-1])
                if -120 < rss < 0:
                    rows[k].append([t,float(x[1]),freq,rss])
            else:
                rss = float(x[3])
                if -120 < rss < 0:
                    rows[k].append([t,rss])
        except (ValueError, IndexError):
            continue
    aux = {}
    for k,w in [('MAGN',5),('WIFI',4),('BLE4',2)]:
        q = np.asarray(rows[k],float).reshape(-1,w)
        q = q[np.isfinite(q).all(1)]
        aux[k] = q[np.argsort(q[:,0],kind='stable')]
    return aux


def records(year,part):
    if part not in PARTS or year not in YEARS:
        raise ValueError('Only local development data')
    if year=='2018':
        with ipin2018.archive() as z:
            for i,name in enumerate(ipin2018.split_members(z.namelist())[part]):
                yield i,z.read(name)
        return
    manifest = json.loads((ROOT/'models'/('ipin'+year)/'splits.json').read_text('utf8'))
    prefix = f'{year}_IPIN_Competition_Track03/'+PREFIX[year][PARTS.index(part)]
    file = os.environ['ARCHIVE25'] if year=='2025' else LOCAL/f'{year}_IPIN_Competition_Track03.zip'
    with ZipFile(file) as z:
        index = {hashlib.sha256(n.encode()).hexdigest():n for n in z.namelist()
                 if n.startswith(prefix) and n.lower().endswith('.txt')}
        for i,record in enumerate(manifest['splits'][part]):
            if record['id']!=f'{part}-{i:03}': raise ValueError('Source order')
            blob = z.read(index[record['source_id']])
            if hashlib.sha256(blob).hexdigest()!=record['sha256']: raise ValueError('Unknown source')
            yield i,blob


def target(job):
    yr,part,i = job
    if part not in PARTS or yr not in YEARS or type(i)!=int or i<0: raise ValueError(job)
    if STORE.resolve().is_relative_to(ROOT.resolve()): raise ValueError('External cache required')
    return STORE/yr/f'{part}-{i:03}.npz'


def prepare():
    for yr in YEARS:
        for part in PARTS:
            counts = []
            for i,blob in records(yr,part):
                p = target((yr,part,i))
                p.parent.mkdir(parents=True, exist_ok=True)
                if not p.exists():
                    arrays = parse(blob,yr)
                    tmp = p.with_suffix('.partial')
                    with tmp.open('wb') as f: np.savez(f,**arrays)
                    tmp.replace(p)
                else:
                    with np.load(p,allow_pickle=False) as f: arrays = dict(f)
                counts.append([len(arrays[k]) for k in ('MAGN','WIFI','BLE4')])
            print(yr,part,len(counts),np.sum(counts,0),np.sum(np.array(counts)>0,0),flush=True)


if __name__=='__main__':
    prepare()
