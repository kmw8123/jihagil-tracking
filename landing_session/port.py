import json,subprocess
from base64 import b64encode
from .locomotion import HERE,NAME,signals,prior,require,digest,update

def verify():
    lock=json.loads((HERE/'walk-lock.json').read_text(encoding='utf8'))
    raw,sha=signals.cache('validation')
    model=prior.CACHE/NAME
    require(digest(model.read_bytes())==lock['training']['model'] and sha==lock['validation'],'Source')
    with subprocess.Popen(['node',str(HERE/'port.mjs'),str(model)],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for row in raw:
            proc.stdin.write(b64encode(row.astype('<f8').tobytes())+b'\n')
        proc.stdin.close()
        observed=json.loads(proc.stdout.read())
        proc.stdout.close()
        require(proc.wait()==0 and len(raw)==observed['records'],'Portable replay')
    print(observed,flush=True)
    require(observed['decision']==lock['decision'],'Decision difference')
    observed['source']={k:digest((HERE/k).read_bytes().replace(b'\r\n',b'\n')) for k in
       ('locomotion.mjs','port.mjs','port.py','../lift_causal/inertial.mjs')}
    update('walk-port.json',observed)

if __name__=='__main__':
    verify()
