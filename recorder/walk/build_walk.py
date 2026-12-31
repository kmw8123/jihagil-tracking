"""Build and verify a disposable, independently signed recorder for local testing."""

import argparse
import hashlib
import os
import secrets
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build as base
from build import BASE, EXE, JAR, JDK, TOOLS, java, run

AR = "1.58.0"
SHA = "250533f8e8a3190db715bdb704ae6c757d3fe9dac094690c35351d98ddc4a567"


def get_arcore(temp):
    existing = os.environ.get("ARCORE_AAR")
    path = Path(existing) if existing else BASE / ("arcore-" + AR + ".aar")
    if not existing and not path.exists():
        path = temp / "sdk.aar"
        url = f"https://dl.google.com/dl/android/maven2/com/google/ar/core/{AR}/core-{AR}.aar"
        with urllib.request.urlopen(url, timeout=60) as remote, path.open("xb") as local:
            shutil.copyfileobj(remote, local)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("AAR digest mismatch")
    return path


def build(out):
    if base.inside_source(out) or out.exists():
        raise ValueError("Use a new output directory outside this repository")
    base.validate()
    with tempfile.TemporaryDirectory(prefix="jihagil-walk-") as folder:
        aar = get_arcore(Path(folder))
        temp = Path(folder)
        for d in ("classes", "dex", "app", "tests", "gen", "testclasses"):
            (temp / d).mkdir()
        src = temp / "app"
        shutil.copytree(HERE / "src", src / "src")
        shutil.copytree(HERE.parent / "res", src / "res")
        shutil.copyfile(HERE / "AndroidManifest.xml", src / "AndroidManifest.xml")
        for t in (HERE.parent / "tests" / "ArPoseLogTest.java", HERE / "WalkLogTest.java"):
            shutil.copyfile(t, temp / "tests" / t.name)
        with zipfile.ZipFile(aar) as z:
            for f in z.namelist():
                if f.startswith("res/") or f.startswith("jni/") or f == "classes.jar":
                    z.extract(f, temp)
        aapt = TOOLS / ("aapt2" + EXE)
        for part in ("app", "ar"):
            run(
                aapt,
                "compile",
                "--dir",
                src / "res" if part == "app" else temp / "res",
                "-o",
                part + ".zip",
                wd=temp,
            )
        run(
            aapt,
            "link",
            "-I",
            JAR,
            "--manifest",
            src / "AndroidManifest.xml",
            "--java",
            "gen",
            "--extra-packages",
            "com.google.ar.core",
            "-o",
            "base.apk",
            "app.zip",
            "ar.zip",
            wd=temp,
        )
        run(
            *base.compiler(),
            "-classpath",
            str(JAR) + os.pathsep + "classes.jar",
            "-d",
            "classes",
            *sorted((src / "src").glob("*.java")),
            *sorted((temp / "gen").rglob("*.java")),
            wd=temp,
        )
        run(
            *base.compiler(),
            "-classpath",
            "classes",
            "-d",
            "testclasses",
            *sorted((temp / "tests").glob("*.java")),
            wd=temp,
        )
        for name in ("WalkLogTest", "ArPoseLogTest"):
            java(
                "-ea",
                "-cp",
                "classes" + os.pathsep + "testclasses",
                "kr.jihagil.recorder." + name,
                temp,
                wd=temp,
            )
        java(
            "-cp",
            TOOLS / "lib/d8.jar",
            "com.android.tools.r8.D8",
            "--min-api",
            "26",
            "--release",
            "--lib",
            JAR,
            "--output",
            "dex",
            "classes.jar",
            *sorted((temp / "classes").rglob("*.class")),
            wd=temp,
        )
        with zipfile.ZipFile(temp / "base.apk", "a") as z:
            z.write(temp / "dex/classes.dex", "classes.dex", compress_type=zipfile.ZIP_STORED)
            for so in sorted((temp / "jni").rglob("*.so")):
                z.write(
                    so,
                    "lib/" + so.relative_to(temp / "jni").as_posix(),
                    compress_type=zipfile.ZIP_STORED,
                )
        run(TOOLS / ("zipalign" + EXE), "-P", "16", "-f", "4", "base.apk", "aligned.apk", wd=temp)

        # Use a one-off test key. Never load a production or user identity.
        password = temp / "sign-pass"
        password.write_text(secrets.token_urlsafe(36), encoding="ascii")
        key = temp / "sandbox.p12"
        run(
            JDK / ("keytool" + EXE),
            "-genkeypair",
            "-alias",
            "sandbox",
            "-storetype",
            "PKCS12",
            "-keystore",
            key,
            "-storepass:file",
            password,
            "-keypass:file",
            password,
            "-keyalg",
            "RSA",
            "-keysize",
            "3072",
            "-validity",
            "365",
            "-dname",
            "CN=Jihagil Local Test",
            "-noprompt",
            wd=temp,
        )
        sign = TOOLS / "lib/apksigner.jar"
        java(
            "-jar",
            sign,
            "sign",
            "--ks",
            key,
            "--ks-key-alias",
            "sandbox",
            "--ks-pass",
            "file:" + str(password),
            "--v2-signing-enabled",
            "true",
            "--v3-signing-enabled",
            "true",
            "--v4-signing-enabled",
            "false",
            "--out",
            "sandbox.apk",
            "aligned.apk",
            wd=temp,
        )
        check = java(
            "-jar", sign, "verify", "--verbose", "--print-certs", "sandbox.apk", wd=temp, capture=True
        )
        run(TOOLS / ("zipalign" + EXE), "-c", "-P", "16", "4", "sandbox.apk", wd=temp)
        info = run(aapt, "dump", "badging", "sandbox.apk", wd=temp, capture=True)
        assert (
            "v2 scheme (APK Signature Scheme v2): true" in check
            and "v3 scheme (APK Signature Scheme v3): true" in check
        )
        assert "kr.jihagil.recorder.WalkActivity" in info and "versionCode='20000'" in info
        assert not any(
            p in info
            for p in (
                "permission.INTERNET",
                "permission.RECORD_AUDIO",
                "permission.ACCESS_BACKGROUND_LOCATION",
            )
        )
        with zipfile.ZipFile(temp / "sandbox.apk") as z:
            assert z.testzip() is None
            assert "lib/arm64-v8a/libarcore_sdk_jni.so" in z.namelist()
            assert b"WalkLogTest" not in z.read("classes.dex")
            assert not any(f.endswith((".csv", ".p12", ".jks", ".key", ".pwd")) for f in z.namelist())

        assert "package: name='kr.jihagil.recorder.walk.sandbox'" in info
        out.mkdir(exist_ok=False, parents=True)
        apk = out / "Jihagil-Recorder-sandbox.apk"
        shutil.copyfile(temp / "sandbox.apk", apk)
        sha = hashlib.sha256(apk.read_bytes()).hexdigest()
        (out / "verify-android.txt").write_text(
            sha + "  " + apk.name + "\n" + check + "\n" + info, encoding="utf8"
        )
        shutil.copyfile(temp / "android-synthetic.zip", out / "android-synthetic.zip")
        print(apk, apk.stat().st_size, sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    if not __debug__:
        raise SystemExit("Assertions required")
    build(p.parse_args().out.expanduser().resolve())
