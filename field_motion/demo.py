"""In-memory protocol fixtures. No coordinates, labels or paths are written to disk."""
from collections import Counter
from contextlib import contextmanager
from io import BytesIO,StringIO
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED

from field_ready.demo import synthetic
from field_eval import points
from . import HERE,Invalid,check,source
from .study import run

OUT = HERE/'synthetic.json'


def fixture(*,session='demo',delay=0,unique=False,modes=None,ids=(1,2,1),kinds=None):
    template = synthetic(ids,session=session,delay=delay)
    with ZipFile(template) as z:
        data = {name:z.read(name) for name in z.namelist()}
    meta = json.loads(data.pop('meta.json'))
    if unique:
        data['acc.csv'] = data['acc.csv'].replace(b'9.81',b'9.80')
    if modes is not None:
        data['modes.csv'] = ('t_ns,carry,motion\n'+''.join(','.join(map(str,row))+'\n'
                              for row in modes)).encode()
        meta['channels']['modes'].update(count=len(modes),last_ns=modes[-1][0] if modes else -1)
    if kinds is not None:
        lines = data['labels.csv'].decode().splitlines()
        data['labels.csv'] = (lines[0]+'\n'+''.join(row.rsplit(',',1)[0]+','+kind+'\n'
                         for row,kind in zip(lines[1:],kinds,strict=True))).encode()
    raw = BytesIO()
    with ZipFile(raw,'w',compression=ZIP_DEFLATED) as archive:
        for name,blob in data.items():
            archive.writestr(name,blob)
        archive.writestr('meta.json',json.dumps(meta))
    raw.seek(0)
    return raw


@contextmanager
def setup(app,name):
    nodes,_ = points.catalog(app,name)
    a = next(p for p in nodes if p.kind=='출입구')
    b = next(p for p in nodes if p.kind=='승강장' and p.floor!=a.floor)
    visits = (a,b,a)
    _,table = points._sheets(visits,name,True,())
    order = 'station,visit,node_id\n'+''.join(f'{name},{i},{p.node}\n' for i,p in enumerate(visits,1))
    path = Path('synthetic-order.csv')
    nodes_path = Path('synthetic-nodes.json')
    data = {path:order,nodes_path:json.dumps(dict(station=name,points=table))}
    normal = Path.open
    def memory(file,mode='r',*args,**kwargs):
        if file in data:
            return BytesIO(data[file].encode()) if 'b' in mode else StringIO(data[file])
        return normal(file,mode,*args,**kwargs)
    with patch.object(Path,'open',memory):
        yield dict(app=app,station=name,order=path,node_map=nodes_path)


def trial(app,name):
    with setup(app,name) as kwargs:
        def batch(*files):
            return run(**kwargs,files=files,sessions=2)
        prior = batch()
        check(prior['state']=='planned' and prior['plan']['change']==prior['plan']['marks']==4,
              '예정 분모 오류입니다.')
        first = fixture()
        delayed = fixture(session='delayed',unique=True,delay=500_000_001,
                          modes=[(0,'hand','stairs'),(2_000_000_000,'pocket','walk')],
                          kinds=['connector_entry','landing','waypoint'])
        res = batch(first,delayed)
        a,g = res['result']['all'],res['result']['groups']
        check(res['state']=='review_capture' and a['n']==4 and a['missing']==2
              and g['mode']['mixed']['n']==1 and g['mode']['pocket/walk']['n']==2
              and g['facility']['stairs']['n']==1 and res['result']['endpoint_disagrees']==2,
              '혼합 구간 또는 시각 경계 오류입니다.')
        short = batch(first)
        omitted = batch(first,fixture(session='incomplete',ids=(1,1)))
        check(all(r['state']=='review_plan' and r['result'] is None for r in (short,omitted)),
              '일부 누락이 무시됐습니다.')
        try:
            batch(first,fixture(session='renamed'))
        except Invalid as e:
            check('동일한 관성 기록' in str(e),'예상하지 못한 오류입니다.')
        else:
            raise AssertionError('Duplicate accepted')
        return Counter(stations=1,planned=4,scored=a['n'],missing_retained=a['missing'],
                       mixed=g['mode']['mixed']['n'],endpoint_disagrees=res['result']['endpoint_disagrees'],
                       paired=g['facility']['stairs']['n'],blocked=2,duplicates=1)


def stamp():
    return source('demo.py ../field_ready/demo.py')


def main():
    from argparse import ArgumentParser
    p = ArgumentParser()
    p.add_argument('--app',required=True)
    app = p.parse_args().app
    signatures = stamp()
    combined = sum((trial(app,s) for s in points.NAMES),Counter())
    doc = dict(source=signatures,synthetic=True,totals=dict(combined))
    check(stamp()==signatures,'소스가 바뀌었습니다.')
    if OUT.exists():
        check(json.loads(OUT.read_text('utf8'))==doc,'합성 결과가 달라졌습니다.')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')
    print(doc['totals'])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
