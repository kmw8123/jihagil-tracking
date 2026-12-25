"""Repeat every nonmoving start with the identical recorded segment and four axes."""
from .replay import HERE,ROOT,windows
from pathlib import Path
import subprocess,sys,json


def run(app):
    rows=[json.dumps(r,allow_nan=False,separators=(",",":")) for r in windows()]
    subprocess.run(["node",str(HERE/"blocked.mjs"),".",str(ROOT/"stride-ffp1-v1.bin")],
             cwd=app,input="\n".join(rows)+"\n",text=True,encoding="utf8",check=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
