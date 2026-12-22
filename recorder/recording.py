"""Read local Jihagil Recorder sessions. Never extract or print raw location data."""
import csv
import heapq
import io
import json
import math
import sys
import zipfile
from typing import NamedTuple

IMU=('t_ns','recv_ns','x','y','z','accuracy')
HEADERS={'acc':IMU,'gyro':IMU,
         'baro':('t_ns','recv_ns','pressure_pa','accuracy'),
         'gps':('t_ns','recv_ns','latitude','longitude','accuracy_m'),
         'labels':('t_ns','point_id','kind'),
         'modes':('t_ns','carry','motion')}
SENSORS=('acc','gyro','baro','gps')
_HEADERS_V2={**HEADERS,'rotation':IMU}
_HEADERS_V3={**HEADERS,'magnetic':IMU}
_HEADERS_V3_ROT={**_HEADERS_V2,'magnetic':IMU}
_FORMATS={'jihagil.recorder.v1':HEADERS,'jihagil.recorder.v2':_HEADERS_V2,
          'jihagil.recorder.v3':_HEADERS_V3}
VOCAB={'kind':'waypoint entrance gate connector_entry landing platform turn'.split(),
       'carry':'hand pocket other'.split(),
       'motion':'walk run still stairs escalator elevator other'.split()}


class Measurement(NamedTuple):
    recv_ns: int
    t_ns: int
    channel: str
    values: tuple
    quality: float


def _headers(meta):
    # Rotation is independent of magnetometer consent. Both variants require magnetic.csv.
    if meta.get('schema')=='jihagil.recorder.v3' and 'rotation' in meta['channels']:
        return _HEADERS_V3_ROT
    return _FORMATS.get(meta.get('schema'))


def _metadata(z):
    names=z.namelist()
    if names.count('meta.json')!=1:
        raise ValueError('Invalid member list or duplicate')
    if z.getinfo('meta.json').file_size>8192:
        raise ValueError('Invalid metadata size')
    m=json.loads(z.read('meta.json'))
    if not isinstance(m,dict) or not isinstance(m.get('channels'),dict):
        raise ValueError('Invalid recording metadata')
    headers=_headers(m)
    if headers is None or m.get('clock')!='elapsedRealtimeNanos_relative':
        raise ValueError('Unknown format or clock')
    if sorted(names)!=sorted(['meta.json']+[key+'.csv' for key in headers]):
        raise ValueError('Invalid member list or duplicate')
    if set(m['channels'])!=set(headers):
        raise ValueError('Metadata channel mismatch')
    if 'magnetic' in headers:
        stats=m['channels']['magnetic']
        if (not isinstance(stats,dict) or stats.get('state') not in
                ('WAIT','ON','ABSENT','FAILED','NO_PERMISSION')):
            raise ValueError('Invalid magnetic sensor state')
        if (any(type(stats.get(k)) is not int or stats[k]<0 for k in ('count','rejected','max_gap_ns'))
                or type(stats.get('last_ns')) is not int
                or (stats['state']=='ON')!=(stats['count']>0)):
            raise ValueError('Invalid magnetic sensor statistics')
    if m.get('complete') is not True:
        raise ValueError('Incomplete recording')
    if type(m.get('duration_ns')) is not int or m['duration_ns']<0:
        raise ValueError('Invalid duration')
    return m


def _rows(z,meta,channel):
    stats=meta['channels'][channel]
    header=_headers(meta)[channel]
    is_input=channel in SENSORS or channel in ('rotation','magnetic')
    t0=a0=-1
    cnt=max_gap=0
    with z.open(channel+'.csv') as raw:
        rows=csv.reader(io.TextIOWrapper(raw,encoding='utf-8',newline=''))
        if tuple(next(rows,[]))!=header:
            raise ValueError('Unexpected header for '+channel)
        for row in rows:
            if len(row)!=len(header):
                raise ValueError('Unexpected width')
            t=int(row[0])
            if t<0 or t<t0 or t>meta['duration_ns']:
                raise ValueError('Bad sensor clock')
            if is_input:
                a=int(row[1])
                if t==t0 or a<t or a<a0 or a>meta['duration_ns']:
                    raise ValueError('Bad arrival clock')
                vals=tuple(float(n) for n in row[2:-1])
                quality=float(row[-1])
                if not all(math.isfinite(x) for x in (*vals,quality)):
                    raise ValueError('Invalid value')
                if channel=='gps' and (abs(vals[0])>90 or abs(vals[1])>180 or quality<=0):
                    raise ValueError('Invalid GPS')
                if channel=='baro' and vals[0]<=0:
                    raise ValueError('Invalid barometer')
                if channel=='rotation' and sum(v*v for v in vals)>=1.003:
                    raise ValueError('Invalid rotation vector')
                if channel=='magnetic':
                    if not quality.is_integer() or not -(2**31)<=quality<2**31:
                        raise ValueError('Invalid magnetic accuracy flag')
                    if t0>=0:
                        max_gap=max(max_gap,t-t0)
                a0=a
                yield Measurement(a,t,channel,vals,quality)
            else:
                for key,value in zip(header[1:],row[1:]):
                    if key=='point_id':
                        if not 1<=int(value)<=999999:
                            raise ValueError('Invalid point identifier')
                    elif value not in VOCAB[key]:
                        raise ValueError('Invalid annotation')
                yield (t,*row[1:])
            cnt+=1
            t0=t
    if cnt!=stats['count'] or t0!=stats['last_ns']:
        raise ValueError('Incomplete records in '+channel)
    if channel=='magnetic' and max_gap!=stats['max_gap_ns']:
        raise ValueError('Magnetic clock gap mismatch')


def iter_inputs(path, *, include_rotation=False, include_magnetic=False):
    """Merge by receipt time. Rotation and magnetic field are independent opt-ins."""
    with zipfile.ZipFile(path) as z:
        m=_metadata(z)
        channels=SENSORS
        if include_rotation and 'rotation' in m['channels']:
            channels+=('rotation',)
        if include_magnetic and 'magnetic' in m['channels']:
            channels+=('magnetic',)
        yield from heapq.merge(*(_rows(z,m,key) for key in channels))


def reference_only(path):
    """Scorer only. Never pass these tables into inference."""
    with zipfile.ZipFile(path) as z:
        m=_metadata(z)
        return {key:list(_rows(z,m,key)) for key in ('labels','modes')}


def validate(path):
    with zipfile.ZipFile(path) as z:
        m=_metadata(z)
        headers=_headers(m)
        sensors=SENSORS+tuple(k for k in ('rotation','magnetic') if k in headers)
        for channel in headers:
            for _ in _rows(z,m,channel):
                pass
        return {'seconds':round(m['duration_ns']/1e9,2),'stop':m['stop'],
                'events':{key:m['channels'][key]['count'] for key in headers},
                'dropped':{key:m['channels'][key]['rejected'] for key in sensors},
                'longest_gap_s':{key:round(m['channels'][key]['max_gap_ns']/1e9,3) for key in sensors}}


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit("python recording.py <local.zip>")
    print(json.dumps(validate(sys.argv[1]),indent=2))
