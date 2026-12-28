"""Compare the identical interior landmarks, pairing forward vs reverse traversals.
No claim of random sensor masking. Direction, device and walk order can all differ.
"""
from .audit import BASE,DISPLAY,CACHE,building_of,evaluate,np,json,hashlib
from .source import save_json

def compare():
    group={}
    paths=sorted(f for f in (CACHE/'heldout_sources/2017/validation').glob('validation-*.npz')
                 if building_of(f.stem)=='UJIUB')
    index=json.loads((DISPLAY/'index.json').read_text())
    for i,f in enumerate(paths):
        x=DISPLAY/f'screen-external-UJIUB-{i}.npz'
        assert hashlib.sha256(x.read_bytes()).hexdigest()==index[x.name]
        with np.load(f) as g,np.load(x) as z:
            both=bool(len(g['GYRO']) and len(g['PRES']))
            assert both==bool(len(g['GYRO']) or len(g['PRES']))
            y=g['POSI']
            seq=tuple(map(tuple,y[:,1:]))
            e=evaluate(z['t'],z['cautious'],y,z['origin'])[:-1]
            group.setdefault(min(seq,seq[::-1]),{})[both]=(seq,e)
    a=[];b=[]
    for row in group.values():
        x,p=row[True]; y,q=row[False]
        assert x==y[::-1]
        a.extend(p);b.extend(q[::-1])
    a,b=map(np.asarray,(a,b))
    ok=lambda v:(v[:,0]<=5)&(v[:,1]==1)
    h=ok(a);l=ok(b)
    out=dict(routes=len(group),interior_positions=len(a),gyro_and_pressure=int(h.sum()),
             neither=int(l.sum()),gain=int((h&~l).sum()),loss=int((l&~h).sum()),
             floor_both=int(a[:,1].sum()),floor_neither=int(b[:,1].sum()))
    save_json(BASE/'matched.json',out)
    print(out)
if __name__=='__main__':compare()
