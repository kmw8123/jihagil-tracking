"""Fetch small selected members of the public Oxford zip. No extraction from remote names."""
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
import io,re,os,struct,zlib,requests,hashlib,sys

HERE=Path(__file__).resolve().parent
LOCAL=Path(os.getenv('JIHAGIL_DATA',HERE.parents[1]/'station-guide/research/tracking-95-cache'))/'run_motion'
URL=os.getenv('JIHAGIL_OXIOD_URL','')
SIZE=1001156169
PREFIX='Oxford Inertial Odometry Dataset/'
MODES=('running','handheld','pocket')
FILES=['ReadMe.txt']+[m+'/Train.txt' for m in MODES]

class Oxford:
    def __init__(self):
        self.session=requests.Session()
        self.total=0
        if LOCAL.resolve().is_relative_to(HERE.parent.resolve()):raise ValueError('Cache must be private')
        LOCAL.mkdir(parents=True,exist_ok=True)
        catalog=LOCAL/'directory.bin'
        if not catalog.exists():
            eocd=self.bytes(SIZE-22,22)
            if eocd[:4]!=b'PK\x05\x06':raise ValueError('ZIP EOCD')
            n=int.from_bytes(eocd[12:16],'little')
            if not 0<n<200000:raise ValueError('ZIP directory bound')
            catalog.write_bytes(self.bytes(SIZE-22-n,n)+eocd)
        tail=catalog.read_bytes()
        self.delta=SIZE-len(tail)
        self.zip=ZipFile(io.BytesIO(tail))
        self.allowed=set(FILES)

    def bytes(self,start,n):
        if not (0<=start and 0<n<20000000 and start+n<=SIZE):raise ValueError('Member bounds')
        if self.total+n>200000000:raise ValueError('Download limit')
        self.total+=n
        if not URL.startswith('https://'):
            raise ValueError('Configure your authorized HTTPS download URL in JIHAGIL_OXIOD_URL')
        req=f'{start}-{start+n-1}'
        with self.session.get(URL,timeout=(10,50),headers={'Range':'bytes='+req},stream=True) as r:
            if not r.url.startswith('https://') or r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {req}/{SIZE}':
                raise IOError('Partial data not supported')
            out=r.raw.read(n+1)
            if len(out)!=n:raise IOError('Truncated response')
            return out

    def read(self,name):
        if name not in self.allowed:raise ValueError('Not an allowed training member')
        info=self.zip.getinfo(PREFIX+name)
        if info.compress_type not in (ZIP_DEFLATED,ZIP_STORED) or info.file_size>50_000_000:
            raise ValueError('Unexpected member')
        f=LOCAL/(hashlib.sha256(name.encode()).hexdigest()+'.bin')
        if not f.exists():
            offset=info.header_offset+self.delta
            head=self.bytes(offset,30)
            if head[:4]!=b'PK\x03\x04':raise ValueError('Missing local header')
            a,b=struct.unpack_from('<HH',head,26)
            info_data=self.bytes(offset+30,a+b+info.compress_size)
            if info_data[:a].decode()!=PREFIX+name:raise ValueError('Name mismatch')
            data=info_data[a+b:]
        else:data=f.read_bytes()
        raw=zlib.decompress(data,-15) if info.compress_type==ZIP_DEFLATED else data
        if len(raw)!=info.file_size or zlib.crc32(raw)!=info.CRC:raise ValueError('Bad member CRC')
        if not f.exists():f.write_bytes(data)
        return raw

    def pairs(self,mode):
        if mode not in MODES:raise ValueError('Unknown mode')
        rows=self.read(mode+'/Train.txt').decode().splitlines()
        candidates=[]
        for row in rows:
            if re.fullmatch(r'data[0-9]+',row):
                for f in self.zip.filelist:
                    if re.fullmatch(PREFIX+mode+'/'+row+r'/syn/imu[0-9]+\.csv',f.filename):
                        candidates.append(f.filename[len(PREFIX):])
            elif re.fullmatch(r'data[0-9]+/imu[0-9]+\.csv',row):
                folder,name=row.split('/')
                candidates.append(mode+'/'+folder+'/syn/'+name)
            else:raise ValueError('Unknown training member syntax')
        keep=sorted(set(candidates))[:5]
        if len(keep)!=5:raise ValueError('Insufficient training records')
        out=[(n,n.replace('/imu','/vi')) for n in keep]
        for pair in out:
            self.allowed.update(pair)
            self.allowed.add(pair[0].replace('/syn/','/raw/'))  # independent timing audit only
        return out

def fetch():
    ox=Oxford()
    pairs={mode:ox.pairs(mode) for mode in MODES}
    for i in range(5):
        for mode in MODES:
            for name in pairs[mode][i]:ox.read(name)
            print(mode,i+1,'ok',ox.total,flush=True)

if __name__=='__main__':fetch()
