"""Unpack only the four approved station downloads from AI Hub's '파일 목록' tab."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import shutil
import tarfile
from zipfile import ZipFile
from .importer import ROOT, PREFIX, PATTERN

SITES={'gangnam':('D.강남권역_04.강남역',894),'ddp':('A.을지로권역_09.동대문역사공원역',997)}
KNOWN={f'{tag}_{label}.zip.part0':(site,tag,n)
       for site,(label,n) in SITES.items() for tag in ('TL','VL')}


def archives(paths,folder=ROOT):
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        pending={}
        for p in paths:
            package=stack.enter_context(tarfile.open(p,mode='r:'))
            members=package.getmembers()
            if len(members)!=1 or not members[0].isfile():
                raise ValueError('Select a single-file download per archive')
            m=members[0]
            name=Path(m.name).name
            if name not in KNOWN or name in pending or m.size>120_000_000:
                raise ValueError('Unexpected file or duplicated split')
            content=stack.enter_context(package.extractfile(m))
            site,tag,count=KNOWN[name]
            with ZipFile(content) as z:
                names=z.namelist()
                if len(names)!=count or any(a.file_size>25_000_000 for a in z.infolist()):
                    raise ValueError('Unexpected file count or file size')
                for item in names:
                    matched=PATTERN.fullmatch(Path(item).name)
                    if not matched or matched[1] not in PREFIX[site]:
                        raise ValueError('Verify official station region codes')
                if z.testzip() is not None:
                    raise ValueError('ZIP integrity error')
            content.seek(0)
            dest=folder/f'{site}-{tag}.zip'
            pending[name]=dest,content
        if pending.keys()!=KNOWN.keys():
            raise ValueError('Pass four separate TL and VL station downloads')
        for dest,content in pending.values():
            if dest.exists():
                if sha256(dest.read_bytes()).digest()!=sha256(content.read()).digest():
                    raise FileExistsError('A different station version is already cached')
            else:
                with dest.open('xb') as stream:
                    shutil.copyfileobj(content,stream)
            print(dest.name,'OK',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',type=Path,nargs=4)
    archives(parser.parse_args().paths)
