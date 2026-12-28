"""Replay the unchanged phone pipeline in memory. No activity labels or survey endpoints."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run

from perfloc_source import reference, inspect_development as dev
from perfloc_track import raw, marks
from pressure_onset.lift_motion import play
from ..lift_imu_evidence import horizontal
from ..lift_imu_evidence.detector import summarize
from .decode import callbacks

HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads(file.read_text('utf8'))


def store(name,data):
    path = HERE/name
    text = json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2)+'\n'
    if path.exists():
        if path.read_text('utf8')!=text:
            raise ValueError('Fixed result changed')
    else:
        with path.open('x', encoding='utf8', newline='\n') as f:
            f.write(text)


def checks():
    prior = read(horizontal.HERE/'lock.json')
    if prior['files']!=horizontal.script():
        raise ValueError('Motion evidence changed')
    source = horizontal.digest(json.dumps(raw.ready(),sort_keys=True).encode('utf8'))
    if source!=prior['source'] or read(play.HERE/'lock.json')['source']!=play.version():
        raise ValueError('Phone source changed')
    return {k:play.digest(HERE/k) for k in ('PLAN.md','raw_stream.py','decode.py','ROTATION.md',
            '../lift_imu_evidence/lock.json','../lift_imu_evidence/horizontal_lock.json',
            '../../pressure_onset/lift_motion/lock.json')}


def load_all():
    files = checks()
    all_frames = sha256()
    common = sha256()
    outputs = {}
    dropped=affected=0
    with reference.archive() as z:
        streams = dev.index(z)
        for task in ('AS5','AS4','AS1','AS2','AS3','AS6'):
            for unit in raw.DEVICES:
                launch = marks.start(task, unit)[0]
                buf,counter = callbacks(z.read(streams[task,raw.MODELS[unit]]),
                                             round(launch*1000))
                dropped+=counter['invalidRotation']
                affected+=int(counter['invalidRotation']>0)
                packet = b'start\n'+b64encode(buf)+b'\nend\n'
                result = run(['node','--v8-pool-size=1',str(play.HERE/'replay.mjs'),str(play.PACE)],
                             input=packet,stdout=-1,check=True).stdout.strip()
                del packet,buf
                data = json.loads(result)
                if data['events']!=counter['kept']:
                    raise ValueError('Input count mismatch')
                all_frames.update(result)
                if task in ('AS5','AS4'):
                    common.update(result)
                frames = data['frames']
                bins = summarize(raw.load(task,unit),launch)
                outputs[task,unit] = (frames,bins)
                print('Motion streams',len(outputs),'ticks',len(frames),flush=True)
            if task=='AS4' and common.hexdigest()!=read(
                    horizontal.HERE/'horizontal_lock.json')['allBaseline']:
                raise ValueError('Common horizontal streams changed')
    if files!=checks() or len(outputs)!=24:
        raise ValueError('Sensor sources changed')
    store('source.json',dict(files=files,source=all_frames.hexdigest(),common=common.hexdigest(),
          streams=len(outputs),invalidRotation=dropped,affected=affected,frames=sum(len(f) for f,b in outputs.values())))
    return outputs
