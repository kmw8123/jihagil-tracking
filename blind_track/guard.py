"""Pin release inputs (private weight digests only), code, and environment."""
from pathlib import Path
import hashlib
from importlib.metadata import version
import json
import os
import platform
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = '78b4e90e460e020f9f0a4ef912e88c285147afe6'
LOCK = HERE / 'protocol.json'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def fingerprint(path):
    if path.suffix in {'.py', '.md', '.json'}:
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def private():
    data = Path(os.environ['JIHAGIL_DATA']).resolve()
    model = (Path(os.environ['LOCALAPPDATA'])/'Jihagil').resolve()
    for p in (data, model):
        if p == ROOT or ROOT in p.parents:
            raise ValueError('Use private directories outside git')
    return dict(data=data, model=model)


def write(path, data):
    body = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open('x', encoding='utf8', newline='\n') as f:
        f.write(body + '\n')


def manifest(paths):
    if git('diff', '--name-only', BASE, '--', '.', ':(exclude)blind_track',
           ':(exclude)tests/test_blind*', ':(exclude)*.md'):
        raise ValueError('Restore baseline code and artifacts first')
    roots = private()
    inputs = {}
    for name in sorted(paths):
        kind, key = name.split('/', 1)
        path = (roots[kind]/key).resolve()
        if roots[kind] not in path.parents or 'validation' in key or '/test/' in key:
            raise ValueError('Unrecognized external input')
        inputs[name] = fingerprint(path)
    packages = ['numpy', 'scipy', 'scikit-learn', 'joblib', 'threadpoolctl']
    code = [*HERE.glob('*.py'), HERE/'PLAN.md', HERE/'parity.json',
            *(ROOT/'tests').glob('test_blind*.py')]
    return dict(baseline=BASE, inputs=inputs, python=platform.python_version(),
                versions={k: version(k) for k in packages},
                code={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in code})


def freeze():
    if git('rev-parse', 'HEAD') != BASE or LOCK.exists():
        raise ValueError('Initial registration already past')
    paths = json.loads((private()['model']/'blind-preflight01/artifacts.json').read_text('utf8'))
    keys = {f'{a}/{b}' for a, b in paths}
    if len(keys) < 34:
        raise ValueError('Missing required inputs')
    write(LOCK, manifest(keys))


def verify():
    m = json.loads(LOCK.read_text(encoding='utf8'))
    if m != manifest(m['inputs']):
        raise ValueError('Input or software changed since registration')
    git('ls-files', '--error-unmatch', 'blind_track/protocol.json', *m['code'])
    if git('diff', '--name-only', 'HEAD', '--', 'blind_track/protocol.json', *m['code']):
        raise ValueError('Uncommitted protocol')
    return private()['model']/'blind-ipin01'/fingerprint(LOCK)[:16]


if __name__ == '__main__':
    freeze()
