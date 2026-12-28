"""Apply a pinned overlay to a new test tree, never to station-guide."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import tempfile
if __package__:
    from .host_test import test_bridge
else:
    from host_test import test_bridge

ROOT=Path(__file__).resolve().parent
PKG=Path('kr/stationguide/walk')
ANDROID=ROOT.parents[2]/'station-guide/android'
ACTIVITY=ANDROID/'src'/PKG/'StationActivity.java'
SHA='e1c4cbc6b1df4729771182482f2702ae3c5d27b26fc33dbab3e98aee931bc4c6'
LOCAL=os.environ.get('LOCALAPPDATA',str(Path.home()))
SDK=Path(os.getenv('STATION_ANDROID_TOOLS',str(Path(LOCAL)/'StationGuideBuild')))
JAR=SDK/'platform/android-36/android.jar'


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def source():
    data=ACTIVITY.read_bytes().replace(b'\r\n',b'\n')
    require(sha256(data).hexdigest()==SHA,'Review the changed host before applying this test overlay')
    manifest=(ANDROID/'AndroidManifest.xml').read_text('utf8')
    require('android.permission.INTERNET' not in manifest and
            'android.permission.ACCESS_BACKGROUND_LOCATION' not in manifest,'Unexpected test permissions')
    return data.decode('utf8')


def patch(text):
    def edit(before,after):
        nonlocal text
        require(text.count(before)==1,'Unexpected host hook')
        text=text.replace(before,after)
    edit('private AlertDialog prompt;', '''private AlertDialog prompt;
    private MotionBridge motion;''')
    edit('browser.loadUrl(HOME);','''motion=new MotionBridge(this,main,browser,new MotionBridge.Journey(){
            @Override public boolean current(int key){
                return !destroyed&&foreground&&key>0&&key==active&&HOME.equals(browser.getUrl());
            }
            @Override public boolean ready(int key){
                return current(key)&&fine()&&!requesting&&listener!=null&&manager!=null&&
                    (Build.VERSION.SDK_INT<28||manager.isLocationEnabled());
            }
        });
        browser.addJavascriptInterface(motion,"StationMotion");
        browser.loadUrl(HOME);''')
    edit('active=0;detach();','''if(motion!=null)motion.end();
        active=0;detach();''')
    edit('private void detach(){','''private void detach(){
        if(motion!=null)motion.end();''')
    edit('private void accept(Location loc){','''private void accept(Location loc){
        final long receipt=SystemClock.elapsedRealtimeNanos();''')
    edit('send(new JSONObject().put("fix",fix));','''JSONObject message=new JSONObject().put("fix",fix);
            if(motion!=null)motion.attach(message,loc.getElapsedRealtimeNanos(),receipt);
            send(message);''')
    edit('foreground=false;detach();','''if(motion!=null)motion.end();
        foreground=false;detach();''')
    edit('destroyed=true;stopTracking();','''if(motion!=null)motion.end();
        browser.removeJavascriptInterface("StationMotion");
        destroyed=true;stopTracking();''')
    return text


def stage(root):
    require(root.resolve().parent==ROOT and not root.is_symlink(),'Use an isolated local test directory')
    original=source()
    modified=patch(original)
    package=root/'src'/PKG
    package.mkdir(parents=True,exist_ok=False)
    for name in ('StationActivity.java','MotionBridge.java','MotionClock.java'):
        content=modified if name=='StationActivity.java' else (ROOT/name).read_text('utf8')
        with (package/name).open('x',encoding='utf8',newline='\n') as f:
            f.write(content)
    require(source()==original,'Input changed')
    return package


def compile_and_check(root,package):
    tools=next((SDK/'java').glob('jdk-21*'))/'bin'
    def run(tool,*args):
        subprocess.run([tools/(tool+('.exe' if os.name=='nt' else '')),*args],cwd=root,check=True)
    options=['-encoding','UTF-8','--release','8','-Xlint:-options','-proc:none']
    classes=root/'classes'
    classes.mkdir()
    require(JAR.is_file(),'Android 36 android.jar required')
    run('javac',*options,'-classpath',JAR,'-d',classes,*sorted(package.glob('*.java')))
    for name in ('StationActivity','MotionBridge','MotionClock'):
        require((classes/PKG/(name+'.class')).is_file(),'Compilation failed')
    run('javac',*options,'-classpath',classes,'-d',classes,ROOT/'MotionClockTest.java')
    run('java','-cp',classes,'kr.stationguide.walk.MotionClockTest')
    test_bridge(root,classes,run,options)
    print('Android 36 compilation OK, Java 8 target, no APK')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',metavar='NAME',help='keep three Java files under a NEW stage-NAME/src')
    args=parser.parse_args()
    if args.stage is not None:
        require(re.fullmatch(r'[a-zA-Z0-9_-]{1,40}',args.stage),'Use only a name, not a path')
        root=ROOT/('stage-'+args.stage)
        root.mkdir(exist_ok=False)
        print(stage(root).relative_to(ROOT))
    else:
        with tempfile.TemporaryDirectory(prefix='check-',dir=ROOT) as directory:
            root=Path(directory)
            require(root.resolve().parent==ROOT,'Unexpected temporary root')
            compile_and_check(root,stage(root))
    source()


if __name__=='__main__':
    main()
