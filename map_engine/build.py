"""Compile the reviewable projection source once per content hash, outside Git."""

import ctypes as C
import os
import platform
import shutil
import subprocess
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def _compile(root, target):
    if os.name == "nt":
        compiler = "cl /nologo /EHsc /O2 /LD /std:c++17 engine.cpp /Fe:engine.dll"
        if not shutil.which("cl"):
            roots = [
                Path(os.environ[k]) / "Microsoft Visual Studio"
                for k in ("ProgramFiles", "ProgramFiles(x86)")
                if k in os.environ
            ]
            vs = next(
                (
                    p
                    for r in roots
                    for p in sorted(r.glob("*/*/Common7/Tools/VsDevCmd.bat"), reverse=True)
                ),
                None,
            )
            if vs is None:
                raise RuntimeError("Need an x64 MSVC C++17 toolchain, e.g. Visual Studio Build Tools")
            compiler = f'call "{vs}" -no_logo -arch=x64 && {compiler}'
        proc = 'cmd.exe /d /s /c "' + compiler + '"'
    else:
        proc = [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-dynamiclib" if platform.system() == "Darwin" else "-shared",
            "engine.cpp",
            "-o",
            target,
        ]
    done = subprocess.run(proc, cwd=root, capture_output=True)
    if done.returncode:
        import sys

        sys.stderr.buffer.write(done.stdout + done.stderr)
        raise RuntimeError("Could not build native projection engine")


@lru_cache(None)
def library():
    src = Path(__file__).resolve().parents[1] / "native"
    rel = [
        p.relative_to(src)
        for name in ("stage6_semantic", "stage7_lag", "stage8_progress")
        for p in sorted((src / name).glob("*.cpp"))
    ]
    content = {p: (src / p).read_bytes() for p in rel}
    signature = b"".join(content.values()) + Path(__file__).read_bytes()
    key = sha256(signature + platform.platform().encode()).hexdigest()[:24]
    cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "Jihagil" / "map-engine" / key
    cache.mkdir(parents=True, exist_ok=True)
    libname = "engine.dll" if os.name == "nt" else "engine.so"
    path = cache / libname
    if path.is_file():
        return path
    # Parallel station workers compile in independent directories. The first
    # complete build is published atomically. No process sees a partial DLL.
    with TemporaryDirectory(dir=cache) as tmp:
        root = Path(tmp)
        for p, payload in content.items():
            (root / p.parent).mkdir(exist_ok=True)
            (root / p).write_bytes(payload)
        (root / "engine.cpp").write_text(
            '#ifndef _WIN32\n#define __declspec(x)\n#endif\n#include "stage8_progress/native.cpp"\n',
            encoding="utf8",
        )
        _compile(root, libname)
        try:
            (root / libname).rename(path)
        except OSError:
            if not path.is_file():
                raise
    return path


@lru_cache(None)
def bindings():
    lib = C.CDLL(str(library()))
    i, p = C.c_int, C.c_void_p
    spec = {
        "create": (p, [i, p, i, p, i, p]),
        "release": (None, [p]),
        "infer": (None, [p, i, i, i, p, p]),
        "follow": (None, [p, i, p, p, p, p, p, p]),
        "allocate_lag": (p, [p]),
        "release_lag": (None, [p]),
        "guarded_lag": (None, [p, i, p, p, i, p]),
        "progress": (None, [p, i, p, p, p, i, p]),
        "forest": (None, [i, i, p, i, p, p, C.c_double, p]),
    }
    for name, (restype, params) in spec.items():
        func = getattr(lib, name)
        func.restype, func.argtypes = restype, params
    return lib


if __name__ == "__main__":
    print(library())
