"""Check every live output against the private Python reference without passing labels."""
import base64
import json
import subprocess
import sys
from . import evaluate as ev,portable as pp,read,save,check,digest,stamp,HERE,LOCAL


def version(mode):
    return ev.version(mode)|stamp('stream.mjs parity.mjs parity.py result-'+mode+'.json')


def run(mode):
    src=version(mode)
    tag='result-'+mode
    ref=read(tag)
    manifest=LOCAL/mode/'files.json'
    check(sys.byteorder=='little' and ref['mode']==mode and ref['source']==ev.version(mode)
          and digest(manifest)==ref['manifest'],'Not a verified replay')
    index=json.loads(manifest.read_text('utf8'))
    with subprocess.Popen(['node',str(HERE/'parity.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,encoding='utf8') as proc:
        for i,(n,hashval) in enumerate(index):
            file=manifest.parent/f'{i}.bin'
            check(digest(file)==hashval and file.stat().st_size==8*(17*n+24*((n+1)//2)),'Bad input')
            data=base64.b64encode(file.read_bytes()).decode('ascii')
            proc.stdin.write(json.dumps(dict(mode=mode,n=n,data=data))+'\n')
        output,_=proc.communicate()
        check(proc.returncode==0,'JS error')
    a=json.loads(output)
    print(mode,a,flush=True)
    check(a['walks']==ref['counts']['walks'] and a['ticks']==ref['counts']['ticks'],'Incomplete playback')
    for key,z in zip(pp.VARIANTS,a['stats'],strict=True):
        check(z['active']==ref['counts'][key] and z['peak']<=1.e-6 and not z['wrong']
              and not z['wrongFloor'] and not z['absent'] and z['missing']==ref['motion'][key]['missing'],
              'Playback mismatch '+key)
    check(src==version(mode),'Sources changed')
    save('parity-'+mode,dict(source=src,mode=mode,**a))


if __name__=='__main__':
    run(sys.argv[1])
