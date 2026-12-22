"""End-to-end synthetic zip test with the local station geometry and trained score."""
import io,json,sys
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
import numpy as np
from recorder.recording import _HEADERS_V3_ROT
from stationmap import load_station
from . import field


def sample(session,seed,alternate=False,gap=False,no_mag=False,fix=None):
    rows={k:[] for k in _HEADERS_V3_ROT}
    for j in range(501):
        ns=j*20_000_000
        if not gap or not 207<=j<=306:
            rows['acc'].append([ns,ns,0.,0.,9.81+.1*np.sin(.25*j+seed),3])
            rows['gyro'].append([ns,ns,0,0,.001*seed,3])
        if j%5==0:
            rows['baro'].append([ns,ns,101325,3])
        if fix is not None and 300<=j<=450 and j%50==0:
            rows['gps'].append([ns,ns,float(fix[0]),float(fix[1]),5.])
        rows['rotation'].append([ns,ns,0,0,0,3])
        if not no_mag:
            rows['magnetic'].append([ns,ns,9+np.cos(j*.04),15,-39,3])
    rows['labels']=[[t*10**9,2 if alternate and t>1 else 1,'waypoint'] for t in (1,3,5,7,9)]
    rows['modes']=[[0,'hand','walk'],[5000000000,'pocket','run' if alternate else 'walk']]
    meta=dict(schema='jihagil.recorder.v3',session=session,clock='elapsedRealtimeNanos_relative',
        complete=True,duration_ns=10**10,stop='user',channels={})
    f=io.BytesIO()
    with ZipFile(f,'w',compression=ZIP_DEFLATED) as z:
        for k,header in _HEADERS_V3_ROT.items():
            data=rows[k]
            z.writestr(k+'.csv','\n'.join(','.join(map(str,row)) for row in (header,*data))+'\n')
            meta['channels'][k]=dict(count=len(data),last_ns=data[-1][0] if data else -1,rejected=0,
                state='ON' if data else 'ABSENT',max_gap_ns=max([0]+[b[0]-a[0] for a,b in zip(data,data[1:])]))
        z.writestr('meta.json',json.dumps(meta))
    f.seek(0)
    return f


def check(root):
    weights=field.models()
    for name in ('gangnam','ddp','wangsimni'):
        station=load_station(root,name)
        nodes=list(station.node_names)
        table={1:nodes[0],2:nodes[-1]}
        seen=(set(),set())
        atlas,n=field.reference([sample('survey',1)],station,table,False,seen)
        assert n==4
        def trace(other):
            raw,start=field.open_session(sample('test',2,alternate=other),station,table,False,(set(),set()))
            return field.track(raw,start,station.geo,atlas,weights)
        t,views,n=trace(False)
        assert n>0
        tt,a,k=trace(True)
        np.testing.assert_array_equal(t,tt)
        for key in views:
            np.testing.assert_array_equal(views[key],a[key])
        for example in (sample('survey',2),sample('copy',1)):
            try:
                field.open_session(example,station,table,False,seen)
            except field.field.InputError:
                continue
            raise AssertionError('Repeated recording accepted')
        def grade(**kwargs):
            return field.aggregate([sample('survey',1)],[sample('test',2,**kwargs)],
                                   station,table,False,weights)
        b=grade(gap=True)
        assert all(r['references']==4 and r['no_fix']>=1 for r in b['all'].values())
        assert set(b['by_carry_motion'])=={'hand/walk','pocket/walk'}
        missing=grade(no_mag=True)
        assert missing['magnetic_ticks']==0 and missing['all']['short']==missing['all']['baseline']
        geo={}
        for k,node in table.items():
            _,lat,lon,f=station.reference(node)
            geo[k]=dict(latitude=float(lat),longitude=float(lon),level=int(f))
        local=field.aggregate([sample('survey',1)],[sample('test',2,gap=True)],station,geo,True,weights)
        assert local['reference_type']=='survey_wgs84' and local['all']==b['all']
        print(name,'synthetic ZIP, two reference types, missing IMU, fallback, duplicates and label independence passed')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions must be enabled')
    check(Path(sys.argv[1]))
