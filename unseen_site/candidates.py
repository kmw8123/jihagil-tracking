"""Historical 74.46% only. Oracle opportunity, not an attainable replay or a training input."""
from collections import Counter
from .audit import BASE,DISPLAY,CACHE,building_of,xy,json,np,hashlib
from temporal_vote import frames
from .source import save_json

def run():
    result={}
    hashes=json.loads((DISPLAY/'index.json').read_text())
    for s in ('CAR','UJITI','UJIUB'):
        c=Counter()
        paths=sorted(f for f in (CACHE/'heldout_sources/2017/validation').glob('validation-*.npz') if building_of(f.stem)==s)
        for i,f in enumerate(paths):
            x=DISPLAY/f'screen-external-{s}-{i}.npz'
            assert hashlib.sha256(x.read_bytes()).hexdigest()==hashes[x.name]
            with np.load(x) as z, np.load(f) as m, np.load(DISPLAY.parent/'corridor-posterior-v1'/f'external-{s}-{i}.npz') as raw:
                y=m['POSI']
                np.testing.assert_array_equal(z['t'],raw['t'])
                np.testing.assert_allclose(z['origin'],raw['origin'])
                d={k:raw[k] for k in ('v','z','score','reference')}
                d['base']=z['previous']
                actual=z['cautious']
                idx=z['t'].searchsorted(y[1:,0],side='right')-1
                assert (idx>=0).all() and (y[1:,0]-z['t'][idx]<=.501).all()
                coord=xy(y[1:],z['origin'])
            target=coord[:,0]+1j*coord[:,1]
            wrong=(actual[idx,2]==y[1:,3])&(abs(frames.field.coords(actual)[idx]-target)>5.)
            ix=idx[wrong];j=ix//2*2
            if len(ix)==0:continue
            valid,begin,u,_=frames.field.parts(d)
            allowed=valid[ix]&(begin[ix]<=j)
            _,loc,mask=(np.concatenate(a) for a in zip(*frames.batches(d,j),strict=True))
            candidate=loc+(u[ix]-u[j])[:,None]
            hit=(abs(candidate-target[wrong,None])<=5.)&mask&allowed[:,None]
            fresh=hit[:,:8].any(1);past=hit[:,8:].any(1)
            c.update(dict(xy_only=len(j),available_now=int(fresh.sum()),history_only=int((~fresh&past).sum()),
                          unavailable=int((~allowed).sum()),outside=int((allowed&~fresh&~past).sum())))
        result[s]=dict(c)
    result['all']=dict(sum((Counter(x) for x in result.values()),Counter()))
    assert result['all']['xy_only']==119 and sum(result['all'].values())==238
    save_json(BASE/'opportunities.json',result)
    print(result)
if __name__=='__main__':run()
