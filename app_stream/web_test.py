"""Host JVM replay into an in-memory WebView comparison exercise. Local cache only."""
from pathlib import Path
import json,os,subprocess,sys,tempfile
from phone_motion.replay import inputs,ROOT,NAME
from .native.android_check import SDK

HERE=Path(__file__).resolve().parent


def packets():
    ids={'acc':0,'gyro':1,'rotation':2,'baro':3}
    jdk=next((SDK/'java').glob('jdk-21*'))/'bin'
    data=[]
    for events in inputs():
        for t,c,v in events:
            # The prior replay supplies Pa, Android sensor callbacks deliver hPa.
            values=[v[0]/100] if c=='baro' else v
            data.append(' '.join(map(str,[t,ids[c],*values])))
        data.append('end')
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([jdk/'javac.exe','--release','8','-encoding','UTF-8','-Xlint:-options',
            '-d',d,HERE/'native/MotionClock.java',HERE/'ClockReplay.java'],check=True)
        run=subprocess.run([jdk/'java.exe','-cp',d,'kr.stationguide.walk.ClockReplay'],
              input=('\n'.join(data)+'\n').encode(),stdout=subprocess.PIPE,check=True)
    batches=[json.loads(x) for x in run.stdout.splitlines()]
    assert len(batches)==81*42
    return [batches[i:i+81] for i in range(0,len(batches),81)]


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    profile=Path(os.environ['LOCALAPPDATA'])/'Jihagil'/'test-app-stream-28'
    payload=json.dumps(packets(),separators=(',',':'),allow_nan=False).encode()
    subprocess.run(['node',str(HERE/'bundle.mjs'),str(root),str(ROOT/NAME),str(profile)],
                   input=payload,cwd=root,check=True)
