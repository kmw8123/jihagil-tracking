"""Replay the existing development sensor windows. No station truth or user data."""
from pathlib import Path
import json
import subprocess
import sys
from phone_motion.replay import inputs,ROOT,NAME


def run(app):
    script=Path(__file__).resolve().with_suffix('.mjs')
    cmd=['node',str(script),str(app),str(ROOT/NAME)]
    with subprocess.Popen(cmd,cwd=app,text=True,encoding='utf8',stdin=subprocess.PIPE) as p:
        for rows in inputs():
            p.stdin.write(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
        p.stdin.close()
        if p.wait():
            raise RuntimeError('Map replay did not finish')


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
