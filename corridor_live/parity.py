"""Read frozen development estimates via the existing guarded loaders. No scoring labels."""
from collections import Counter
from contextlib import contextmanager
import json
import subprocess
from . import ARMS,MODES,ATOL,HERE,check,hashes,read


@contextmanager
def worker():
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                          encoding='ascii',bufsize=1) as child:
        def ask(rows):
            line=json.dumps(rows,separators=(',',':'),allow_nan=False)
            child.stdin.write(line+'\n')
            answer=child.stdout.readline()
            check(answer.endswith('\n'),'Missing JS reply')
            return json.loads(answer)
        try:
            yield ask
        finally:
            child.stdin.close()
            check(child.wait(timeout=30)==0,'Local adapter failed')


def differential(ask,base,w,tag,expected,damped):
    import numpy as np
    from corridor_posterior.evaluate import display
    v=w['v']
    def array(values):
        check(not np.isinf(values).any(),'Infinite estimate')
        return np.where(np.isnan(values),None,values).tolist()
    columns=(base,w['raw_previous'],w['raw_'+tag],np.column_stack((v.real,v.imag)),w['q_'+tag])
    rows=list(zip(*map(array,columns),strict=True))
    output=np.asarray(ask(rows),float)
    check(output.shape==(len(base),7),'JS output shape')
    both={}
    for method,start,ref in [('follow',0,expected),('damp',3,damped)]:
        result=output[:,start:start+3]
        check(np.array_equal(np.isfinite(result),np.isfinite(ref)) and
              np.array_equal(result[:,2],ref[:,2],equal_nan=True),'Availability or floor mismatch')
        valid=np.isfinite(ref).all(1)
        check(np.allclose(result,ref,atol=ATOL,rtol=0.,equal_nan=True),'Position mismatch')
        gap=np.linalg.norm(result[valid,:2]-ref[valid,:2],axis=1)
        worst=float(gap.max(initial=0.))
        check(worst<=ATOL,'Euclidean tolerance')
        counts=display(base,result)
        both[method]=dict(max_abs_m=worst,**{k:int(n) for k,n in counts.items()})
    # A held movement stays at the prior point despite a nontrivial request.
    held=np.zeros(len(base),bool)
    z=damped[:,0]+1j*damped[:,1]
    goal=expected[:,0]+1j*expected[:,1]
    held[1:]=(np.diff(z)==0.)&(abs(goal[1:]-z[:-1])>.1)
    check(np.array_equal(output[:,6],held),'Reversal state mismatch')
    both['damp']['held']=int(held.sum())
    return both


def sources(mode):
    import numpy as np
    from survey_reverse import fusion,replay
    check(mode in MODES,'Unknown development schedule')
    rows={}
    if mode=='research':
        idx=fusion.inputs.ready()
        rows={(s,i):(d['base'],d['t'],d['origin']) for s,i,d in fusion.inputs.rows(mode,idx)}
    for s,i,w in replay.rows(mode):
        if mode=='external':
            base=w['previous']
        else:
            base,t,origin=rows.pop((s,i))
            check(np.allclose(t,w['t'],atol=1.e-7,rtol=0.) and
                  np.allclose(origin,w['origin'],atol=1.e-7,rtol=0.),'Unmatched time or plane')
        check(np.allclose(np.diff(w['t']),.5,rtol=0.,atol=1.e-6),'Irregular time')
        yield base,w
    check(not rows,'Unmatched development baseline')


def run():
    import numpy as np
    from survey_reverse import cross
    before=hashes()
    groups={}
    with worker() as ask:
        for mode in MODES:
            original=read('../survey_reverse/cross-'+mode)
            check(original['source']==cross.version(mode),'Reference dependency changed')
            output={k:{name:Counter() for name in ('follow','damp')} for k in ARMS}
            counts=Counter()
            for base,w in sources(mode):
                ref=cross.relative(base,w)
                counts.update(walks=1,ticks=len(base),gaps=int((~np.isfinite(base).all(1)).sum()))
                for arm,tag in zip(ARMS,('previous','augmented','blend'),strict=True):
                    damped=ref['damp'] if arm=='augmented' else cross.damp(ref[arm])
                    scores=differential(ask,base,w,tag,ref[arm],damped)
                    for k,v in scores.items():
                        c=output[arm][k]
                        c['max_abs_m']=max(c['max_abs_m'],v.pop('max_abs_m'))
                        c.update(v)
            counts=dict(counts)
            groups[mode]=dict(controls=counts,arms=output)
            print(mode,counts,flush=True)
    check(before==hashes(),'Source changed during parity run')
    return dict(source=before,groups=groups,tolerance_m=ATOL)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    from .verify import verify
    with threadpool_limits(limits=1):
        doc=run()
    verify(doc)
    path=HERE/'parity.json'
    if path.exists():
        check(read('parity')==doc,'Replay changed')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')
