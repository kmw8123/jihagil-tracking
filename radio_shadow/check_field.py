"""Synthetic Android ZIP integration checks, never counted as field performance."""
import argparse
from pathlib import Path
import numpy as np
from magnetic_visits.check_field import sample
from magnetic_visits import field
from stationmap import load_station
from . import field as local


def check(root):
    weights=field.models()
    for key in ('gangnam','ddp','wangsimni'):
        station=load_station(root,key)
        nodes=list(station.node_names)
        table={1:nodes[0],2:nodes[-1]}
        survey={}
        for i,node in table.items():
            _,lat,lon,f=station.reference(node)
            survey[i]=dict(latitude=float(lat),longitude=float(lon),level=int(f))
        fix=survey[1]['latitude']+.00022,survey[1]['longitude']
        def evaluate(measured=False,**kwargs):
            return field.aggregate([sample('ref',1)],[sample('query',2,fix=fix,**kwargs)],
                station,survey if measured else table,measured,weights,compare_gps=True)
        no_mag=evaluate(no_mag=True)
        assert not no_mag['magnetic_ticks']
        assert no_mag['all']['raw_off']==no_mag['all']['conservative']
        gap=evaluate(gap=True)
        other=evaluate(True,gap=True)
        assert gap['all']==other['all'] and gap['reference_type']!=other['reference_type']
        assert set(gap['by_carry_motion'])=={'hand/walk','pocket/walk'}
        assert set(gap['all'])==set(local.KEYS)
        assert all(x['references']==4 and x['no_fix']>=1 for x in gap['all'].values())
        atlas,_=field.reference([sample('ref',1)],station,table,False,(set(),set()))
        def trace(**kw):
            raw,start=field.open_session(sample('query',2,**kw),station,table,False,(set(),set()))
            return local.track(raw,start,station.geo,atlas,weights)
        t,data,n=trace(fix=fix)
        _,alt,_=trace(fix=fix,alternate=True)
        _,absent,_=trace()
        assert n and np.any(t<6.)
        for k,x in data.items():
            np.testing.assert_array_equal(x,alt[k])
            np.testing.assert_array_equal(x[t<6.],absent[k][t<6.])
            np.testing.assert_array_equal(x[:,2],data['raw_gps'][:,2])
            assert np.nanmax(abs(np.diff(local.phone.xy(x))))<=1.50001
        for k in ('raw_off','off'):
            np.testing.assert_array_equal(data[k],absent[k])
        for a,b in [('raw_off','raw_gps'),('off','gps'),('off','conservative')]:
            np.testing.assert_allclose(absent[a],absent[b],atol=1.e-8,rtol=0.)
        assert np.any(abs(local.phone.xy(data['raw_gps'])-local.phone.xy(data['raw_off']))>1.e-8)
        print(key,'passed: GPS delay, missing GPS/magnetometer, changed labels, IMU gap, two reference types')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    check(parser.parse_args().root)
