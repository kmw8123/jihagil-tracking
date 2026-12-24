"""Read a local Wi-Fi sidecar without printing paths, tokens, or locations."""
import argparse
import json
import re
from zipfile import ZipFile, BadZipFile
from .recording import _metadata

HEADER=b't_ns,recv_ns,ap_tag,rssi_dbm,frequency_mhz\n'
ROW=re.compile(rb'([0-9]{1,19}),([0-9]{1,19}),([0-9a-f]{32}),(-[0-9]{1,3}),([0-9]{4,5})\n')
STATE=('WAIT','ON','DISABLED','NO_PERMISSION','ABSENT','FAILED')
COUNTS=('duration_ns','requests','refused','results','accepted','rejected')


def _check(valid):
    if not valid:
        raise ValueError('Invalid Wi-Fi archive or unmatched session')


def _read(sensors,sidecar):
    with ZipFile(sensors) as z:
        linked=_metadata(z)
    with ZipFile(sidecar) as z:
        _check(sorted(z.namelist())==['wifi-meta.json','wifi.csv'])
        _check(z.getinfo('wifi-meta.json').file_size<=2048 and
               z.getinfo('wifi.csv').file_size<=64*1024*1024)
        m=json.loads(z.read('wifi-meta.json'))
        _check(isinstance(m,dict) and set(m)=={'schema','session','clock','state',*COUNTS})
        _check(m['schema']=='jihagil.wifi.v1' and m['state'] in STATE and
               m['clock']==linked['clock'] and isinstance(m['session'],str) and
               re.fullmatch('[0-9a-f]{16}',m['session']) and m['session']==linked['session'])
        _check(all(type(m[k]) is int and 0<=m[k]<(1<<63) for k in COUNTS))
        _check(m['duration_ns']<=linked['duration_ns'] and m['refused']<=m['requests'])
        _check(m['accepted']<=1000000 and (not m['accepted'] or m['results']>0))
        records=[]
        last={}
        arrival=-1
        with z.open('wifi.csv') as f:
            _check(f.readline(128)==HEADER)
            while line:=f.readline(128):
                r=ROW.fullmatch(line)
                _check(r is not None)
                t,recv,key,db,hz=r.groups()
                t,recv,db,hz=map(int,(t,recv,db,hz))
                _check(last.get(key,-1)<t<=recv<=m['duration_ns'] and arrival<=recv
                       and recv-t<=5_000_000_000 and -127<=db<0 and 2000<=hz<=71000)
                _check(len(records)<m['accepted'])
                arrival=recv
                last[key]=t
                records.append((recv,t,key,db,hz))
        _check(len(records)==m['accepted'])
    return m,records


def summary(sensors,sidecar):
    m,rows=_read(sensors,sidecar)
    return {k:m[k] for k in ('state','requests','refused','results','accepted','rejected')}|{
        'distinct_channels':len({r[2] for r in rows}),
        'receipts':len({r[0] for r in rows}),
        'max_delay_ms':max(((recv-t)/1e6 for recv,t,*_ in rows),default=None)}


def packets(sensors,sidecar,channels,*,survey=False):
    """Use a private, installation-local dict. Only a training survey may expand it."""
    m,rows=_read(sensors,sidecar)
    _check(m['state']!='FAILED')
    _check(isinstance(channels,dict) and set(channels.values())==set(range(len(channels))))
    for recv,t,key,db,hz in rows:
        if key not in channels:
            if not survey:
                continue
            channels[key]=len(channels)
        yield {'time':recv/1e9,'age':(recv-t)/1e9,'db':db,'kind':0,'source':channels[key]}


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Print local aggregate counts only')
    p.add_argument('sensors')
    p.add_argument('wifi')
    args=p.parse_args()
    try:
        print(json.dumps(summary(args.sensors,args.wifi),indent=2))
    except (ValueError,KeyError,TypeError,RuntimeError,OSError,BadZipFile):
        raise SystemExit('Unable to read or pair the two local archives') from None
