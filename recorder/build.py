"""Small build helpers for the walk logger. All outputs use a new directory."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
BASE = Path(
    os.environ.get(
        "STATION_ANDROID_TOOLS", Path(os.environ.get("LOCALAPPDATA", Path.home())) / "StationGuideBuild"
    )
).resolve()
SDK = os.getenv("ANDROID_SDK_ROOT") or os.getenv("ANDROID_HOME")
if SDK:
    TOOLS = Path(SDK) / "build-tools" / "36.0.0"
    JAR = Path(SDK) / "platforms" / "android-36" / "android.jar"
else:
    TOOLS = BASE / "tools" / "android-16"
    JAR = BASE / "platform" / "android-36" / "android.jar"


def jdk_bin():
    if os.getenv("JAVA_HOME"):
        return Path(os.environ["JAVA_HOME"]) / "bin"
    matches = sorted((BASE / "java").glob("jdk-21*"))
    if matches:
        return matches[-1] / "bin"
    path = shutil.which("javac")
    if not path:
        raise SystemExit("Set JAVA_HOME to your JDK 21 installation")
    return Path(path).parent


JDK = jdk_bin()


def run(*args, wd, capture=False):
    proc = subprocess.run(
        list(map(str, args)), cwd=wd, check=True, stdout=subprocess.PIPE if capture else None
    )
    return proc.stdout.decode("utf8") if capture else None


def java(*args, wd, capture=False):
    return run(JDK / ("java" + EXE), "-Dfile.encoding=UTF-8", *args, wd=wd, capture=capture)


def inside_source(path):
    return path.resolve().is_relative_to(HERE.parent)


def compiler():
    return [JDK / ("javac" + EXE), "-encoding", "UTF-8", "--release", "8", "-Xlint:-options"]


def validate():
    for path in (
        JDK / ("java" + EXE),
        JDK / ("javac" + EXE),
        JDK / ("keytool" + EXE),
        JAR,
        TOOLS / ("aapt2" + EXE),
        TOOLS / ("zipalign" + EXE),
        TOOLS / "lib/d8.jar",
        TOOLS / "lib/apksigner.jar",
    ):
        if not path.is_file():
            sys.exit(
                f"Missing {path}. Set JAVA_HOME (JDK 21) and ANDROID_SDK_ROOT (android-36, build-tools 36.0.0)"
            )
