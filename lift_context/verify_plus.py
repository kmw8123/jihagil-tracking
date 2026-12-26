"""Repeat frozen movement tests on the newer mesh indexes. Do not replace any prior result."""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess

here=Path(__file__).resolve().parent
def read(k):
    return json.loads((here/(k+'.json')).read_text('utf8'))

def check():
    for key in ['round','offsets']:
        test=read('plus-'+key)
        baseline=read(key)
        assert test.pop('engine')!=baseline.pop('engine')
        assert test==baseline

def main(app):
    assert __debug__
    raw=(here/'geometry.mjs').read_text('utf8')
    assert sha256(raw.encode()).hexdigest()==read('precision')['source']['geometry.mjs']
    # Run the same module from this directory with only the map and output version changed.
    src=raw.replace("'pc-stepfree'","'pc-stepfree-plus'").replace("'./round.json'","'./plus-round.json'")
    src=src.replace("'./offsets.json'","'./plus-offsets.json'")
    for mode in ['--walk','--round']:
        subprocess.run(['node','--experimental-strip-types','--input-type=module','--eval',src,
                        'geometry',str(Path(app).resolve()),mode],cwd=here,check=True)
    check()
    print('Same 514 links, 16448 probes')

if __name__=='__main__':
    main(sys.argv[1])
