"""Exercise all application map readers with generated visits and in-memory ZIPs."""
import argparse
from hashlib import sha256
from io import BytesIO,StringIO
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED

from field_eval import points
from recorder.recording import HEADERS,IMU
from . import HERE,hashes,check
from .audit import run


def synthetic(ids=(1,2,1),*,session='private-demo',delay=0,baro=True,
              version=3,background=False,times=None,complete=True):
    headers=dict(HEADERS)
    if version>=2:
        headers['rotation']=IMU
    if version>=3:
        headers['magnetic']=IMU
    rows={k:[] for k in headers}
    for i in range(201):
        t=i*20_000_000
        rows['acc'].append((t,t,0,0,9.81,3))
        rows['gyro'].append((t,t+delay,0,0,0,3))
        if baro and i%5==0:
            rows['baro'].append((t,t,101325,3))
        if version>=2:
            rows['rotation'].append((t,t,0,0,0,3))
        if version>=3:
            rows['magnetic'].append((t,t,12,16,15,3))
    times=times if times is not None else range(1,len(ids)+1)
    rows['labels']=[(int(t*1.e9),k,'waypoint') for t,k in zip(times,ids,strict=True)]
    rows['modes']=[(0,'hand','walk'),(1_500_000_000,'pocket','walk')]
    meta=dict(schema='jihagil.recorder.v'+str(version),session=session,complete=complete,
              clock='elapsedRealtimeNanos_relative',duration_ns=6_000_000_000,
              stop='background' if background else 'user',channels={})
    out=BytesIO()
    with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
        for k,h in headers.items():
            data=rows[k]
            meta['channels'][k]=dict(count=len(data),last_ns=data[-1][0] if data else -1,
                rejected=0,max_gap_ns=max((b[0]-a[0] for a,b in zip(data,data[1:])),default=0),
                state='ON' if data else ('DISABLED' if k=='gps' else 'ABSENT'))
            z.writestr(k+'.csv',''.join(','.join(map(str,row))+'\n' for row in [h,*data]))
        z.writestr('meta.json',json.dumps(meta))
    out.seek(0)
    return out


def exercise(app,station):
    # A numbering test only. No route is inferred from a pair of map nodes.
    nodes,_=points.catalog(app,station)
    a=next(p for p in nodes if p.kind=='출입구')
    b=next(p for p in nodes if p.kind=='승강장' and p.floor!=a.floor)
    visits=(a,b,a)
    _,numbers=points._sheets(visits,station,True,())
    order='station,visit,node_id\n'+''.join(f'{station},{i},{v.node}\n' for i,v in enumerate(visits,1))
    order_file=Path('synthetic-order.csv')
    map_file=Path('synthetic-nodes.json')
    data={order_file:order,map_file:json.dumps(dict(station=station,points=numbers))}
    native=Path.open
    def memory(file,mode='r',*args,**kwargs):
        if file in data:
            return BytesIO(data[file].encode()) if 'b' in mode else StringIO(data[file])
        return native(file,mode,*args,**kwargs)
    with patch.object(Path,'open',memory):
        def trial(records):
            return run(app,station,order_file,map_file,records,evaluate=True)
        good=synthetic()
        late=synthetic(session='second-demo',delay=500_000_001,baro=False)
        result=trial([good,late])
        check(result['state']=='review_capture' and result['counts']['planned_scored']==4
              and result['counts']['imu_missing']==2 and result['tracking']['references']==4
              and result['tracking']['no_fix']>=2,'Dropped missing frames')
        hold=trial([good,synthetic((1,1),session='third-demo')])
        check(hold['state']=='review_plan' and hold['tracking'] is None
              and hold['counts']['missing_visits']==1 and hold['counts']['planned_scored']==4,
              'Omission was not caught')
    return dict(nodes=len(nodes),scored_controls=4,missing_imu_retained=2,
                planned_with_omission=4,blocked_batches=1)


def run_demo(app):
    src={**hashes(),'demo.py':sha256(
        (HERE/'demo.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    rows=[exercise(app,station) for station in points.NAMES]
    total={k:sum(r[k] for r in rows) for k in rows[0]}
    return dict(source=src,synthetic=True,stations=len(rows),totals=total)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--app',required=True)
    doc=run_demo(Path(p.parse_args().app))
    path=HERE/'synthetic.json'
    if path.exists():
        check(json.loads(path.read_text('utf8'))==doc,'Changed synthetic checks')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')
    print(doc['totals'])
