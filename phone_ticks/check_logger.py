"""Check the Android writer itself with the recorder's existing artificial inputs."""
from pathlib import Path
import json
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .replay import replay

HERE = Path(__file__).resolve().parent
RECORDER = HERE.parent / "recorder"


def jdk():
    if os.environ.get("JAVA_HOME"):
        return Path(os.environ["JAVA_HOME"]) / "bin"
    if shutil.which("javac") and shutil.which("java"):
        return Path(shutil.which("javac")).parent
    base = Path(os.getenv("STATION_ANDROID_TOOLS", Path(os.getenv("LOCALAPPDATA", ".")) / "StationGuideBuild"))
    return next((f / "bin" for f in (base / "java").glob("jdk-21*")), None)


def check(*, with_model=False):
    tools = jdk()
    if tools is None:
        raise FileNotFoundError("JDK required for Android writer verification")
    # The temporary classes and artificial ZIPs live for the duration of this test only.
    with TemporaryDirectory(dir=HERE, prefix=".synthetic-") as tmp:
        work = Path(tmp)
        subprocess.run([str(tools / "javac"), "-encoding", "UTF-8", "-d", str(work),
                        str(RECORDER / "src/kr/jihagil/recorder/SessionLog.java"),
                        str(RECORDER / "tests/SessionLogTest.java")], check=True, cwd=work)
        subprocess.run([str(tools / "java"), "-ea", "-cp", str(work),
                        "kr.jihagil.recorder.SessionLogTest", str(work)],
                       check=True, cwd=work, stdout=subprocess.DEVNULL)
        report = {name: replay(work / (name + ".zip"), rotation=True, with_model=with_model)
                  for name in ("test", "nogps", "pose", "field", "both", "ABSENT", "WAIT", "FAILED")}
        for name in ("test", "both"):
            report[name + "_10ms"] = replay(work / (name + ".zip"), rotation=True,
                                            with_model=with_model, delay_ms=10)
        return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-model", action="store_true")
    print(json.dumps(check(with_model=parser.parse_args().with_model), sort_keys=True, indent=2))
