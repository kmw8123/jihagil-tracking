"""Build the isolated navigation renderer in memory; no APK or assets copied."""
from pathlib import Path
import subprocess
import sys
from phone_motion.replay import ROOT,NAME

if __name__=='__main__':
    app=Path(sys.argv[1]).resolve()
    script=Path(__file__).resolve().with_suffix('.mjs')
    subprocess.run(['node',str(script),str(app),str(ROOT/NAME)],cwd=app,check=True)
