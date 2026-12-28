"""Replay NIST AS5 with Android callbacks in memory only."""
from base64 import b64encode
from collections import Counter
from hashlib import sha256
from pathlib import Path
from subprocess import run
from struct import pack
import json
from perfloc_source import sensors, reference, inspect_development as dev
from perfloc_track import raw, marks
from graph_walker.fetch import ROOT

HERE = Path(__file__).resolve().parent
PACE = ROOT/'stride-ffp1-wu-v1.bin'


def digest(f):
    return sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def version():
    scripts = ('PLAN.md','play.py','replay.mjs','../../app_stream/axis.mjs',
        '../../phone_ticks/live.mjs','../../imu_bridge/live.mjs','../../imu_bridge/input.mjs',
        '../../stride_bridge/live.mjs','../../perfloc_source/sensors.py',
        '../../perfloc_source/inspect_development.py','../../perfloc_track/marks.py')
    return {k:digest(HERE/k) for k in scripts} | dict(archive=reference.SPEC[1],
         pace=sha256(PACE.read_bytes()).hexdigest())


def callbacks(blob, start):
    origin = None
    last = 0
    seen = {}
    counts = Counter(kept=0, earlier=0, duplicateOrReverse=0, adjusted=0, maxShiftNs=0)
    buf = bytearray()
    for event in sensors.iter_events(blob):
        k = event.sensor_type
        if k not in (1,4,11):
            continue
        recv = (event.receipt_ms-start)*1000000
        if recv<0:
            counts['earlier'] += 1
            continue
        if origin is None:
            origin = event.event_ns-recv
        t = event.event_ns-origin
        if t<=seen.get(k,-1):
            counts['duplicateOrReverse'] += 1
            continue
        seen[k] = t
        last = max(last,recv,t)
        if last>recv:
            counts['adjusted'] += 1
            counts['maxShiftNs'] = max(counts['maxShiftNs'],last-recv)
        xyz = event.values[:3]
        if k==11 and len(event.values)>=4 and event.values[3]<0:
            xyz = tuple(-x for x in xyz)
        assert 0<=t<=last<86400e9
        buf.extend(pack('<6d',t,last,k,*xyz))
        counts['kept'] += 1
    assert set(seen)=={1,4,11}
    return buf,counts


def predict():
    source = version()
    cases = {}
    counts = {}
    out = sha256()
    with reference.archive() as z:
        streams = dev.index(z)
        for device in raw.DEVICES:
            start = round(marks.start('AS5',device)[0]*1000)
            buf, numbers = callbacks(z.read(streams['AS5', raw.MODELS[device]]),start)
            payload = b'start\n'+b64encode(buf)+b'\nend\n'
            result = run(['node',str(HERE/'replay.mjs'),str(PACE)],input=payload,
                        stdout=-1,check=True).stdout.strip()
            out.update(result)
            packet = json.loads(result)
            assert packet['events']==numbers['kept']
            cases[device] = packet['frames']
            numbers.update(frames=len(packet['frames']),late=packet['late'])
            counts[device] = numbers
            print('Replayed',len(cases),numbers['frames'],flush=True)
    assert source==version() and len(cases)==4
    return cases,dict(source=source,counts=counts,frames=out.hexdigest())


def store(file,record):
    new = json.dumps(record,allow_nan=False,indent=2,ensure_ascii=False)+'\n'
    if file.exists():
        assert file.read_text('utf8')==new
    else:
        file.write_text(new,encoding='utf8',newline='\n')


if __name__=='__main__':
    cases,seal = predict()
    store(HERE/'lock.json',seal)
    from .score import report
    report(cases,seal)
