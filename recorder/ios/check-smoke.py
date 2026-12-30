"""Simulator-only fixture. Never reads a physical phone or writes to a repository."""
from pathlib import Path
import csv, json, sys, time

def check(directory):
    for _ in range(90):
        for file in Path(directory).glob('*/session.json'):
            meta=json.loads(file.read_text())
            if meta.get('status')=='complete':return verify(file.parent,meta)
        time.sleep(1)
    raise RuntimeError('No complete simulator fixture found')

def verify(folder,meta):
    assert meta['schema']=='jihagil.walk.v2' and meta['platform']=='ios'
    assert meta['session_id']==folder.name and meta['duration_ns']>0
    expected={'imu':'t_ns,recv_ns,kind,x,y,z','location':'t_ns,recv_ns,provider,lat,lon,accuracy_m',
              'pose':'t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason'}
    for name,header in expected.items():
        with (folder/(name+'.csv')).open(encoding='utf8') as stream:
            head,*rows=csv.reader(stream)
        assert head==header.split(',') and rows
        for row in rows:
            assert len(row)==len(head)
            assert 0<=int(row[0])<=int(row[1])<=meta['duration_ns']
        if name=='imu':
            assert [r[2] for r in rows]==['acc','gyro','baro','mag']
            assert rows[2][4:]==['',''] and float(rows[2][3])==1013
        elif name=='location':assert rows[0][2]=='corelocation'
        else:
            assert [r[2] for r in rows]==['paused','tracking','stopped']
            assert not any(rows[0][3:10]+rows[2][3:10])
            assert list(map(float,rows[1][3:10]))==[1,2,3,0,0,0,1]
    print('Simulator launch, automatic save, three CSV headers, timestamps and pose states OK')

if __name__=='__main__':check(sys.argv[1])
