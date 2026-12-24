"""Freeze floors first. Return only causal development predictions, no scoring labels."""
import numpy as np
from route_transfer import site17 as site
from level_trace import study
from survey_reverse import cross, fusion, replay as reverse, read, check
from walk_graph import predict as wp

ARMS = ('original','pressure','pressure_graph','pressure_features',
        'trace','trace_graph','trace_features')


def with_level(base, f):
    if (base.ndim!=2 or base.shape[1]!=3 or f.shape!=(len(base),)
        or np.isinf(base).any() or np.isinf(f).any()
        or not np.array_equal(np.isfinite(base),np.broadcast_to(np.isfinite(f[:,None]),base.shape))):
        raise ValueError('Expected the same availability mask for the full state')
    out = base.astype(float,copy=True)
    out[:,2] = f
    return out


def screen(atlas, a, scores, fresh, floor):
    """Change the graph and downstream display histories only, never the sensor scores."""
    base = with_level(a['base'],floor)
    if len(scores)!=2 or a['v'].shape!=floor.shape or fresh.shape!=floor.shape:
        raise ValueError('Unpaired replay')
    fields = dict(v=a['v'])
    for key,p in zip(('previous','augmented'),scores,strict=True):
        out,raw,x = reverse.run(atlas,p,dict(base=base,v=a['v']),fresh)
        fields[key],fields['raw_'+key],fields['q_'+key] = out,raw,x
    out = cross.damp(fusion.apply(fields['previous'],fields,'follow'))
    np.testing.assert_array_equal(np.isfinite(out),np.isfinite(base))
    np.testing.assert_array_equal(out[:,2],floor)
    return out


def pair(w,a,atlas,nets,keys,reference):
    """Same predictions supply both graph-only and rewritten feature controls."""
    np.testing.assert_array_equal(a['t'],w['t'])
    np.testing.assert_array_equal(a['v'],w['v'])
    for name in reference:
        np.testing.assert_array_equal(reference[name][:,:2],reference['original'][:,:2])
    result = dict(reference)
    n = len(w['t'])//2
    short = {k:v[:n] for k,v in a.items() if k in ('base','t','v')}
    def estimates(f):
        d = dict(t=a['t'],v=a['v'],base=with_level(a['base'],f))
        streams = []
        for net in nets:
            p,fresh = wp.score_stream(w,d,net,'external',keys)
            np.testing.assert_array_equal(a['fresh'],fresh)
            streams.append(p)
        return streams
    def replay(scores,f):
        full = screen(atlas,a,scores,a['fresh'],f)
        cut = screen(atlas,short,[p[:n] for p in scores],a['fresh'][:n],f[:n])
        np.testing.assert_allclose(full[:n],cut,rtol=0,atol=1.e-7,equal_nan=True)
        return full
    before = reference['original'][:,2]
    np.testing.assert_array_equal(before,a['base'][:,2])
    original = estimates(before)
    np.testing.assert_allclose(replay(original,before),reference['original'],rtol=0,atol=1.e-7,equal_nan=True)
    for name in ('pressure','trace'):
        f = reference[name][:,2]
        same = next((s for s in ('original','pressure') if s!=name
                     and np.array_equal(f,reference[s][:,2],equal_nan=True)),None)
        for suffix in ('graph','features'):
            label = name+'_'+suffix
            if same is not None:
                # Deterministic reuse for identical inputs, never based on the outcomes.
                result[label] = result['original' if same=='original' else same+'_'+suffix].copy()
            else:
                result[label] = replay(original if suffix=='graph' else estimates(f),f)
    return result


def _rows(levels=None):
    manifest = site.ready()
    control = read('../level_trace/aggregate')
    study.verify(control)
    policy = control['training']
    graph_index = wp.ready('external')
    initial,adjusted = cross.prepare('external')
    check(len(initial)==len(adjusted)==9,'Development cohort')
    building = None
    for original,corrected in zip(initial,adjusted,strict=True):
        s,i,row,views = original
        check(corrected[:2]==(s,i) and s in site.SITES,'Alignment')
        if levels is not None and (s,i) not in levels:
            continue
        if building!=s:
            train = site.training(s,manifest)
            classifier = study.model.train(train)
            info = policy['buildings'][s]
            check(info['training_scans']==classifier['n'] and info['records']==len(train),'Training drift')
            nets = wp.network(s,'external'),reverse.train.load(s,'external')
            for key in ('points','centres'):
                np.testing.assert_array_equal(nets[0][key],nets[1][key])
            keys = wp.g.learn.h.channels(train)
            atlas = wp.transition.Map(wp.learn.load(s),nets[0])
            building = s
        name = site.codes(s,'validation')[i]
        a = wp.load('external',s,i,graph_index)
        w = site.load(s,name,manifest)
        check(not {'mark','z','POSI'}&set(w),'Unexpected label')
        np.testing.assert_array_equal(w['t'],row['t'])
        np.testing.assert_array_equal(a['origin'],row['origin'])
        if levels is not None:
            f = np.asarray(levels[s,i],dtype=float)
            check(np.isin(f[np.isfinite(f)],classifier['levels']).all(),'Unknown floor')
            b = with_level(views['damp'],f)
            ref = dict(original=views['damp'],pressure=b,trace=b)
            out = pair(w,a,atlas,nets,keys,ref)
            yield s,i,dict(t=a['t'],origin=a['origin'],v=a['v'],graph=out['trace_graph'],
                           features=out['trace_features'])
            continue
        with np.load(site.release.SITE/'validation'/(name+'.npz'),allow_pickle=False) as f:
            p = f['PRES']
        check(not len(p) or p[0,0]<=w['t'][0],'Late pressure')
        b = corrected[3]['damp']
        trace = study.display(classifier,w,b,p,policy['power'])[0]['trace']
        n = len(b)//2
        early = study.display(classifier,w,b[:n],p[p[:,0]<=w['t'][n-1]],policy['power'])[0]['trace']
        np.testing.assert_array_equal(trace[:n],early)
        ref = dict(original=views['damp'],pressure=b,trace=trace)
        out = pair(w,a,atlas,nets,keys,ref)
        yield s,i,dict(t=a['t'],origin=a['origin'],v=a['v'],has_pressure=bool(len(p)),**out)


def rows():
    """Yield site, local ordinal and in-memory arrays. No evaluation references are read."""
    yield from _rows()


def redirect(levels):
    """Pass a subset of (site, ordinal) -> (n,) causal predicted levels, never labels."""
    allowed = {(s,i) for s in site.SITES for i in range(wp.count(s))}
    check(bool(levels) and set(levels)<=allowed,'Unknown development input')
    yield from _rows(levels)
