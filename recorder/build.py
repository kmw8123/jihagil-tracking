"""Run Python 3.10+ on Windows. Unsynced build cache, independent local test signature."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BASE = Path(os.getenv("STATION_ANDROID_TOOLS", Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "StationGuideBuild")).resolve()
JDK = next((BASE / "java").glob("jdk-21*")) / "bin"
TOOLS = BASE / "tools/android-16"
JAR = BASE / "platform/android-36/android.jar"
APK = "Jihagil-Recorder-1.3.0.apk"
VERIFY = "verify-recorder-1.3.0.txt"
NAME = "kr.jihagil.recorder.RecorderActivity"


def run(*args, wd, capture=False):
    proc = subprocess.run(list(map(str, args)), cwd=wd, check=True, stdout=subprocess.PIPE if capture else None)
    return proc.stdout.decode("utf8") if capture else None


def java(*args, wd, capture=False):
    return run(JDK / "java.exe", "-Dfile.encoding=UTF-8", *args, wd=wd, capture=capture)


def inside_source(p):
    return p.is_relative_to(HERE.parent)


def check_logger(tmp, src, compile_args):
    tests = tmp / "tests"
    tests.mkdir()
    run(*compile_args, "-d", tests, src/"src/kr/jihagil/recorder/SessionLog.java",
        src/"src/kr/jihagil/recorder/WifiLog.java",src/"tests/WifiLogTest.java",
        src/"tests/SessionLogTest.java", wd=tmp)
    java("-ea", "-cp", tests, "kr.jihagil.recorder.SessionLogTest", tmp, wd=tmp)
    java("-ea", "-cp", tests, "kr.jihagil.recorder.WifiLogTest", tmp, wd=tmp)
    for name in ("check_archive.py", "check_magnetic.py", "check_wifi.py"):
        run(sys.executable, "-B", "-X", "utf8", HERE/"tests"/name, tmp, wd=tmp)


def compiler():
    return [JDK / "javac.exe", "-encoding", "UTF-8", "--release", "8", "-Xlint:-options"]


def tests_only():
    if inside_source(BASE):
        raise ValueError("Use an Android tool location outside the project")
    with tempfile.TemporaryDirectory(prefix="recorder-check-", dir=BASE) as location:
        check_logger(Path(location), HERE, compiler())


def package(out):
    # No private keys or field downloads in a project checkout.
    if inside_source(BASE) or inside_source(out):
        raise ValueError("Use locations outside the project for output and Android tools")
    if (out/APK).exists() or (out/VERIFY).exists():
        raise FileExistsError("Choose a new --out directory to preserve this existing build")
    private = BASE / "local-signing" / "jihagil-recorder"
    private.mkdir(parents=True, exist_ok=True)
    store = private / "recorder.p12"
    password = private / "key.pwd"
    with tempfile.TemporaryDirectory(prefix="recorder-", dir=BASE) as location:
        tmp = Path(location)
        src = tmp / "app"
        src.mkdir()
        # Only manifest, Java source and drawable resources. Never copy recordings or env files.
        for name in ("src", "res", "tests"):
            shutil.copytree(HERE/name, src/name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        classes, dex = tmp/"classes", tmp/"dex"
        classes.mkdir()
        dex.mkdir()
        compile_args = compiler()
        check_logger(tmp, src, compile_args)
        run(*compile_args, "-classpath", JAR, "-d", classes, *sorted((src/"src").rglob("*.java")), wd=tmp)
        aapt = TOOLS / "aapt2.exe"
        run(aapt, "compile", "--dir", src/"res", "-o", tmp/"resources.zip", wd=tmp)
        run(aapt, "link", "-I", JAR, "--manifest", HERE/"wifi/AndroidManifest.xml", "-o", tmp/"app.apk",
            tmp/"resources.zip", wd=tmp)
        java("-cp", TOOLS/"lib/d8.jar", "com.android.tools.r8.D8", "--min-api", "26", "--release", "--lib",
             JAR, "--output", dex, *sorted(classes.rglob("*.class")), wd=tmp)
        with zipfile.ZipFile(tmp/"app.apk","a") as z:
            z.write(dex/"classes.dex","classes.dex",compress_type=zipfile.ZIP_STORED)
        run(TOOLS/"zipalign.exe","-f","-p","4",tmp/"app.apk",tmp/"aligned.apk",wd=tmp)
        if not store.exists():
            if not password.exists():
                password.write_text(secrets.token_urlsafe(36),encoding="ascii")
            run(JDK/"keytool.exe","-genkeypair","-alias","local-field-test","-storetype","PKCS12","-keystore",store,
                "-storepass:file",password,"-keypass:file",password,"-keyalg","RSA","-keysize","3072","-validity","10000",
                "-dname","CN=Jihagil Sensor Recorder Local Test, O=Jihagil, C=KR","-noprompt",wd=tmp)
        sign = TOOLS / "lib/apksigner.jar"
        java("-jar",sign,"sign","--ks",store,"--ks-key-alias","local-field-test","--ks-pass","file:"+str(password),
             "--v2-signing-enabled","true","--v3-signing-enabled","true","--v4-signing-enabled","false",
             "--out",tmp/"signed.apk",tmp/"aligned.apk",wd=tmp)
        check=java("-jar",sign,"verify","--verbose","--print-certs",tmp/"signed.apk",capture=True,wd=tmp)
        assert "Verified using v2 scheme (APK Signature Scheme v2): true" in check,check
        assert "Verified using v3 scheme (APK Signature Scheme v3): true" in check,check
        run(TOOLS/"zipalign.exe","-c","-p","4",tmp/"signed.apk",wd=tmp)
        info=run(aapt,"dump","badging",tmp/"signed.apk",capture=True,wd=tmp)
        assert NAME in info and re.search(r"(?:minSdkVersion|sdkVersion):'26'",info),info[:800]
        assert "targetSdkVersion:'36'" in info
        assert "versionCode='10300'" in info and "versionName='1.3.0'" in info
        assert "uses-feature-not-required: name='android.hardware.sensor.compass'" in info,info
        assert set(re.findall(r"uses-permission: name='([^']+)'", info)) == {
            "android.permission.ACCESS_COARSE_LOCATION", "android.permission.ACCESS_FINE_LOCATION",
            "android.permission.ACCESS_WIFI_STATE", "android.permission.CHANGE_WIFI_STATE"}
        assert "uses-feature-not-required: name='android.hardware.wifi'" in info
        with zipfile.ZipFile(tmp/"signed.apk") as z:
            assert z.testzip() is None
            assert not any(n.startswith("assets/") or n.endswith((".p12",".pwd",".csv",".json")) for n in z.namelist())
            d=z.read("classes.dex")
            assert b"SessionLogTest" not in d and b"recorder/RecorderActivity" in d
            assert b"WifiLogTest" not in d and b"WifiCapture" in d and b"AndroidKeyStore" in d
            assert b"getScanResults" in d and b"startScan" in d
            assert b"magneticEnabled" in d and b"magnetic" in d
        out.mkdir(parents=True, exist_ok=True)
        apk=out/APK
        with (tmp/"signed.apk").open("rb") as signed, apk.open("xb") as dst:
            shutil.copyfileobj(signed,dst)
        digest=hashlib.sha256(apk.read_bytes()).hexdigest()
        with (out/VERIFY).open("x",encoding="utf8") as result:
            result.write(check+"\n"+info+"\nSHA256 "+digest+"\n")
        print(f"{NAME}\n{apk}\n{apk.stat().st_size} bytes\nSHA256 {digest}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=BASE/"recorder-out")
    p.add_argument("--tests-only",action="store_true",help="Run synthetic checks without packaging or signing")
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    args=p.parse_args()
    if args.tests_only:
        tests_only()
    else:
        package(args.out.resolve())
