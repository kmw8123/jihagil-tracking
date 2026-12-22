"""Only prior private training/development caches. Never extract or download archives."""
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from pathlib import Path
import io,os,zlib,hashlib,re
import numpy as np
from .model import inputs,HERE

BASE=Path(os.environ.get('JIHAGIL_DATA',HERE.parents[1]/'station-guide/research/tracking-95-cache'))
WU=Path(os.environ.get('JIHAGIL_CARRY_CACHE',BASE/'carry'))
OX=BASE/'run_motion'
MODES=('handheld','pocket','running')


def target(t,xy,end):
    good = np.isfinite(xy).all(1)
    tm = t[good]
    if not len(tm):raise ValueError('No reference')
    edge = end[:,None]+np.array([-1.,-.5,0.])
    j = np.searchsorted(tm,edge,side='right')-1
    if np.any(j<0) or np.any(edge-tm[j]>.0200001):raise ValueError('Reference gap')
    return np.linalg.norm(np.diff(xy[good][j],axis=1),axis=2).sum(1)


def row(imu,xy,place,pace):
    t=imu[:,0]
    ends=np.arange(1.,np.floor(t[-1])+.001)
    x=inputs(imu,ends)
    y=target(t,xy,ends)
    if not len(y) or not np.isfinite(x).all():raise ValueError('Invalid session')
    return (place,pace,x,y)


def wudataset(part):
    if part not in ('train','development'):raise ValueError('Only development data are permitted')
    allow = set(range(1,9)) if part=='train' else {9,10}
    rows=[]
    people=set()
    chunks=set()
    with ZipFile(WU/'WUDataset.zip') as z:
        for i,name in enumerate(n for n in z.namelist() if n.endswith('.csv')):
            match=re.match(r'^vicon/subject([0-9]+)/([^/]+)/([^/]+)/',name)
            if not match or int(match[1]) not in allow or match[2]=='conbination_scene':continue
            people.add(int(match[1]))
            d=np.load(WU/'local'/f'{i}.npy',mmap_mode='r',allow_pickle=False)
            u=np.asarray(d[:,:7],float)
            for j in range(0,len(u)-799,800):
                chunks.add(hashlib.sha256(u[j:j+800,1:].astype('<f4').tobytes()).digest())
            place='hand' if match[2]=='hand_hold' else 'pocket' if match[2].endswith('_pocket') else 'other'
            rows.append(row(u,np.asarray(d[:,7:9]),place,match[3]))
    if people!=allow or len(rows)!=(129 if part=='train' else 42):raise ValueError('Unexpected split')
    return rows,people,chunks


def oxford():
    """Use only five preselected pairs per training list from the local OxIOD cache."""
    directory=ZipFile(io.BytesIO((OX/'directory.bin').read_bytes()))
    prefix='Oxford Inertial Odometry Dataset/'
    def read(name):
        info=directory.getinfo(prefix+name)
        if info.compress_type not in (ZIP_STORED,ZIP_DEFLATED) or info.file_size>50_000_000:
            raise ValueError('Unexpected member')
        data=(OX/(hashlib.sha256(name.encode()).hexdigest()+'.bin')).read_bytes()
        raw=zlib.decompress(data,-15) if info.compress_type==ZIP_DEFLATED else data
        if len(raw)!=info.file_size or zlib.crc32(raw)!=info.CRC:raise ValueError('Bad Oxford cache')
        return raw
    rows=[]
    for mode in MODES:
        names=[]
        for f in read(mode+'/Train.txt').decode().splitlines():
            if re.fullmatch('data[0-9]+',f):
                names.extend(n[len(prefix):] for n in directory.namelist()
                    if re.fullmatch(prefix+mode+'/'+f+r'/syn/imu[0-9]+\.csv',n))
            elif re.fullmatch(r'data[0-9]+/imu[0-9]+\.csv',f):
                names.append(mode+'/'+f.replace('/','/syn/'))
            else:raise ValueError('Unexpected member selection')
        if len(set(names))<5:raise ValueError('Missing published training pairs')
        for name in sorted(set(names))[:5]:
            a=np.loadtxt(io.BytesIO(read(name)),delimiter=',',usecols=range(4,13))
            xy=np.loadtxt(io.BytesIO(read(name.replace('/imu','/vi'))),delimiter=',',usecols=(2,3))
            if not len(xy)==len(a):raise ValueError('Time base mismatch')
            imu=np.c_[np.arange(len(a))/100.,-9.80665*(a[:,3:6]+a[:,6:9]),a[:,:3]]
            rows.append(row(imu,xy,'pocket' if mode=='pocket' else 'hand',
                            'running' if mode=='running' else 'walking'))
    return rows
