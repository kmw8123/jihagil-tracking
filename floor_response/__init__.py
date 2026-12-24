"""Causal IPIN 2017 local floor responses. No location traces in exports."""


def frozen():
    """Yield the verified nine screens silently, without a scoring reader or label access.

    All rows are reconstructed in memory and checked as a batch before the first
    yield. Each row is (site, ordinal, metadata, views), compatible with pace.
    """
    import json
    import numpy as np
    from threadpoolctl import threadpool_limits
    from . import replay as r
    with threadpool_limits(limits=1):
        expected = json.loads(r.FREEZE.read_text('utf8'))
        r.verify(expected)
        weights = dict(arrival=r.fit.load(),online=r.previous.load()['online'])
        manifest = r.site.ready()
        books = r.books(manifest)
        rows = []
        for s,i,d,g in r.pace.frozen():
            code = r.site.codes(s,'validation')[i]
            w = r.site.load(s,code,manifest)
            np.testing.assert_array_equal(w['t'],d['t'])
            np.testing.assert_array_equal(w['origin'],d['origin'])
            raw = r.previous.sensors(s,'validation',code)
            views,aux,_ = r.compute(w,raw,g['inertial'],books[s],weights)
            for a in (*views.values(),aux,d['t'],d['origin']):
                a.setflags(write=False)
            details = dict(t=d['t'],origin=d['origin'],multi=len(books[s]['profile'][0])>1,
                           pressure=bool(len(raw['PRES'])),aux=aux)
            rows.append((s,i,details,views))
        r.require(len(rows)==9 and r.signature(rows)==expected['signature'],'Changed frozen replay')
    yield from rows
