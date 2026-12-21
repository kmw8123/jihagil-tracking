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
VOCAB={'kind':'waypoint entrance gate connector_entry landing platform turn'.split(),
       'carry':'hand pocket other'.split(),
       'motion':'walk run still stairs escalator elevator other'.split()}


class Measurement(NamedTuple):
    recv_ns: int
    t_ns: int
    channel: str
    values: tuple
    quality: float


def _metadata(z):
    if sorted(z.namelist())!=sorted(['meta.json']+[key+'.csv' for key in HEADERS]):
        raise ValueError('Invalid member list or duplicate')
    if z.getinfo('meta.json').file_size>8192:
        raise ValueError('Invalid metadata size')
    m=json.loads(z.read('meta.json'))
    if m.get('schema')!='jihagil.recorder.v1' or m.get('clock')!='elapsedRealtimeNanos_relative':
        raise ValueError('Unknown format or clock')
    if m.get('complete') is not True:
        raise ValueError('Incomplete recording')
    if type(m.get('duration_ns')) is not int or m['duration_ns']<0:
        raise ValueError('Invalid duration')
    return m


def _rows(z,meta,channel):
    stats=meta['channels'][channel]
    is_input=channel in SENSORS
    t0=a0=-1
    cnt=0
    with z.open(channel+'.csv') as raw:
        rows=csv.reader(io.TextIOWrapper(raw,encoding='utf-8',newline=''))
        if tuple(next(rows,[]))!=HEADERS[channel]:
            raise ValueError('Unexpected header for '+channel)
        for row in rows:
            if len(row)!=len(HEADERS[channel]):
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
                a0=a
                yield Measurement(a,t,channel,vals,quality)
            else:
                for key,value in zip(HEADERS[channel][1:],row[1:]):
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


def iter_inputs(path):
    """Only four sensor streams reach the model, ordered by reception time."""
    with zipfile.ZipFile(path) as z:
        m=_metadata(z)
        yield from heapq.merge(*(_rows(z,m,key) for key in SENSORS))


def reference_only(path):
    """Scorer only. Never pass these tables into inference."""
    with zipfile.ZipFile(path) as z:
        m=_metadata(z)
        return {key:list(_rows(z,m,key)) for key in ('labels','modes')}


def validate(path):
    with zipfile.ZipFile(path) as z:
        m=_metadata(z)
        for channel in HEADERS:
            for _ in _rows(z,m,channel):
                pass
        return {'seconds':round(m['duration_ns']/1e9,2),'stop':m['stop'],
                'events':{key:m['channels'][key]['count'] for key in HEADERS},
                'dropped':{key:m['channels'][key]['rejected'] for key in SENSORS},
                'longest_gap_s':{key:round(m['channels'][key]['max_gap_ns']/1e9,3) for key in SENSORS}}


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit("python recording.py <local.zip>")
    print(json.dumps(validate(sys.argv[1]),indent=2))
