"""Prepare existing validation folds and *already-scored* trajectories for paired analyses."""
from pathlib import Path
import os,sys,json,importlib
from concurrent.futures import ProcessPoolExecutor
from tracking.source import LOCAL,ROOT,parse,dump
from tracking.motion import encode
from tracking.evaluate import evaluate,metrics
from multifloor_heading.extract import parse as orientation,HEADER
from multifloor_heading.track import channels,load_geo,locate
from multifloor_heading.run import SETTINGS
from tracking.score import checksum
import numpy as np

HERE=Path(__file__).resolve().parent
STORE=LOCAL/'pairs02'
YEARS=('2019','2020','2022','2025')
def slots(part):
    for yr in YEARS:
        info=json.loads((ROOT/'models'/('ipin'+yr)/'splits.json').read_text())
        for i,row in enumerate(info['splits'][part]):
            yield yr,part,i

def files(job):
    y,k,i=job
    q=STORE/y
    return q/(k+'-%03d.npz'%i),q/(k+'-%03d-labels.npy'%i)
def freeze(job,r,a,o,y):
    year,part,i=job
    f,q=files(job)
    if f.exists() and q.exists():return
    g=load_geo(year)
    d=channels(r,o,y[0].copy(),g,a)
    b=locate(d,g,*SETTINGS['inertial'])
    if part=='test':
        check=json.loads((ROOT/'multifloor_heading'/(year+'_regression.json')).read_text())['sessions'][i]['inertial']
        assert metrics(evaluate(d['t'],b,y,g['origin']))==check,'Baseline mismatch'
    arrays={**d,**{'raw_'+k:v for k,v in r.items()},**{'obs_'+k:v for k,v in o.items()},
            'a':a,'start':y[0],'base':b}
    assert 'raw_POSI' not in arrays
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.with_suffix('.part').open('wb') as out:np.savez(out,**arrays)
    f.with_suffix('.part').replace(f)
    np.save(q,y)

def record(job):
    f,_=files(job)
    with np.load(f,allow_pickle=False) as z:vals=dict(z)
    raw={k[4:]:v for k,v in vals.items() if k.startswith('raw_')}
    o={k[4:]:v for k,v in vals.items() if k.startswith('obs_')}
    d={k:v for k,v in vals.items() if '_' not in k and k not in ('start','base','a')}
    return raw,o,d,vals['start'],vals['a'],vals['base']

def validation(job):
    year,k,i=job
    name=f'{k}-{i:03}.npz'
    def get(part):
        with np.load(LOCAL/year/part/name,allow_pickle=False) as z:return dict(z)
    raw=get('validation');y=raw.pop('POSI')
    freeze(job,raw,get('ahrs')['a'],get('features'),y)

def historical(year):
    import tracking.source as source
    source.YEAR=year
    if year=='2022':os.environ['JIHAGIL_ARCHIVE']=str(LOCAL/'2022_IPIN_Competition_Track03.zip')
    if year=='2025':os.environ['JIHAGIL_ARCHIVE']=os.environ['ARCHIVE25']
    reader=importlib.import_module('discovery.ipin'+year if year in ('2019','2020') else 'tracking.source')
    with reader.archive() as z:
        for i,name in enumerate(reader.split_members(z.namelist())['test']):
            job=(year,'test',i)
            if all(p.exists() for p in files(job)):continue
            blob=z.read(name)
            raw=parse(blob);raw.pop('POSI')
            a=orientation(blob,headerless=HEADER not in blob[:8192])
            y=reader.scoring_refs(z,name)
            freeze(job,raw,a,encode(raw,y[0,0]),y)
            print(year,i,'reproduction matched',flush=True)

def main():
    assert not STORE.resolve().is_relative_to(ROOT)
    os.environ['ARCHIVE25']=os.environ['JIHAGIL_ARCHIVE']
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(historical,y) for y in ['2022','2025','2019','2020']]
        tasks.extend(pool.submit(validation,j) for j in slots('validation'))
        for i,f in enumerate(tasks):
            f.result()
            if i%10==0:print(i,flush=True)
if __name__=='__main__':main()
