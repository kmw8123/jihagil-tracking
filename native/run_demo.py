"""Build and run the original progress kernel in an isolated temporary folder."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    src = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="progress-") as out:
        root = Path(out)
        # Keep all object, executable, import library and debug files out of the repo.
        shutil.copyfile(src/"demo.cpp", root/"demo.cpp")
        for folder in ("stage6_semantic", "stage7_lag", "stage8_progress"):
            (root/folder).mkdir()
            for f in (src/folder).glob("*.cpp"):
                shutil.copyfile(f, root/folder/f.name)
        if os.name == "nt" and (shutil.which("cl") or "CXX" not in os.environ):
            compiler = "cl /nologo /EHsc /O2 /std:c++17 demo.cpp /Fe:demo.exe"
            if not shutil.which("cl"):
                roots = [Path(os.environ[k])/"Microsoft Visual Studio"
                         for k in ("ProgramFiles","ProgramFiles(x86)") if k in os.environ]
                vs = next((p for r in roots for p in sorted(
                    r.glob("*/*/Common7/Tools/VsDevCmd.bat"), reverse=True)), None)
                if vs is None:
                    raise SystemExit("C++17 compiler required. Install MSVC or set CXX to g++.")
                compiler = f'call "{vs}" -no_logo -arch=x64 && {compiler}'
            cmd = 'cmd.exe /d /s /c "' + compiler + '"'
        else:
            cmd = [os.environ.get("CXX","c++"),"-std=c++17","-O2","demo.cpp","-o","demo"]
        compiled = subprocess.run(cmd, cwd=root, capture_output=True)
        if compiled.returncode:
            import sys
            sys.stderr.buffer.write(compiled.stdout + compiled.stderr)
            raise SystemExit(compiled.returncode)
        subprocess.run([str(root/("demo.exe" if os.name == "nt" else "demo"))],
                       cwd=root, check=True)


if __name__ == "__main__":
    main()
