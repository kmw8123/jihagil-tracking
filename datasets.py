"""Check the included data or fetch the optional official IPIN archives by version."""
from pathlib import Path
import argparse
import hashlib
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify():
    total=0
    names=set()
    for row in (ROOT/"benchmarks/SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected,key=row.split("  ",1)
        file=ROOT/key
        if key in names or not file.resolve().is_relative_to(ROOT) or not file.is_file() or digest(file)!=expected:
            raise ValueError("Missing, duplicate or modified release file: "+key)
        names.add(key)
        total+=file.stat().st_size
    if not names:
        raise ValueError("Empty release manifest")
    print(len(names),"release files OK,",total,"bytes",flush=True)


def fetch(dest, years):
    from inertial.import_ipin import SOURCES, archive_name
    archive={k:(v[0],v[3]) for k,v in SOURCES.items()}
    if years=="field":
        from real.import_ipin import EXTRA
        archive.update({str(k):v for k,v in EXTRA.items()})
    dest=dest.resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("Keep the original archives outside the repository")
    dest.mkdir(parents=True,exist_ok=True)
    for year,(record,sha) in sorted(archive.items()):
        target=dest/archive_name(year)
        uri=f"https://zenodo.org/records/{record}/files/{target.name}?download=1"
        if target.exists():
            if digest(target)!=sha:
                raise ValueError("Existing file does not match release: "+target.name)
            print("Verified",target.name)
            continue
        print("Fetching",uri,flush=True)
        with TemporaryDirectory(dir=dest) as tmp:
            data=Path(tmp)/target.name
            with urlopen(Request(uri,headers={"User-Agent":"JihagilResearch/1.0"}), timeout=120) as res:
                with data.open("xb") as output:
                    shutil.copyfileobj(res,output,length=1024*1024)
            if digest(data)!=sha:
                raise ValueError("Unexpected archive version: "+uri)
            if target.exists():raise FileExistsError(target)
            data.rename(target)
        print("Verified",target.name)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("verify")
    a=sub.add_parser("ipin")
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--set",choices=["imu","field"],default="imu")
    arg=cli.parse_args()
    if arg.action=="verify":verify()
    else:fetch(arg.out,arg.set)
