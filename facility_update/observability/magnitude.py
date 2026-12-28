"""Post-hoc pressure timing without reading any future samples or modifying the replay."""
from .observe import H,TH,HOME,p,np,pressures,sources,check,sha256
from .grade import signal


def metrics(x):
    return {'p25':round(float(np.percentile(x,25)),3),'median':round(float(np.median(x)),3),
            'p75':round(float(np.percentile(x,75)),3)}


def signed_diagnostics(t,ps,raw,hp,j,direction):
    # Evaluate only the pressure evidence observed at or before output tick j.
    i=max(0,j-4)
    z=-8434.5*direction*np.log(ps[j]/hp[j,0])
    latest=-8434.5*direction*np.log(raw[j]/hp[j,0])
    recent=-8434.5*direction*np.log(ps[j]/ps[i])
    return [z,latest,recent]


def main():
    seal=p.read(HOME/'seal.json')
    check(seal['source']==sources(),'Changed source')
    rows=[]
    index=p.read(p.src.HERE/'sealed.json')['hashes']
    digest=sha256()
    for site,f in p.src.files(p.src.EVAL):
        w=p.src.view(site,f)
        t=w['t']
        hp=pressures(w['p'],w['start'][3])[1:]
        ps=w['p'][1:]
        file=p.src.CACHE/('sealed-'+site+'-'+f.name)
        check(p.sha(file)==index[file.name],'Changed trajectory')
        with np.load(file,allow_pickle=False) as saved:
            level=saved['learned'][:,2]
        good=np.isfinite(level)
        np.testing.assert_array_equal(hp[good,2],level[good])
        with np.load(f,allow_pickle=False) as sensors:
            r=sensors['PRES']
        if not len(r):continue
        ids=r[:,0].searchsorted(t,side='right')-1
        raw=np.where(ids<0,np.nan,r[ids,1])
        for x in (t,hp,ps,raw):digest.update(x.tobytes())
        rows.append((f,t,hp,ps,raw))
    sealed=digest.hexdigest()
    points=[]
    for f,t,hp,ps,raw in rows:
        y=p.src.label(f)
        for a,b in zip(y,y[1:]):
            j=int(t.searchsorted(b[0],side='right'))-1
            if a[3]==b[3] or hp[j,2]==b[3]:continue
            points.append(signed_diagnostics(t,ps,raw,hp,j,np.sign(b[3]-a[3])))
    check(len(points)==8 and np.isfinite(points).all(),'Unexpected count')
    x,raw,trend=np.array(points).T
    check(sum(signal(q)=='right_sign_below_threshold' for q in x)==7,'Mismatch')
    report=dict(source=p.sha(HOME/'magnitude.py'),baseline=p.sha(HOME/'summary.json'),
                evidence_sha256=sealed,post_hoc=True,pressure_errors=len(points),
                threshold_m=round(TH,3),directed_displacement_m=metrics(x),
                raw_displacement_m=metrics(raw),median_gap_to_threshold_m=round(float(np.median(TH-x)),3),
                preceding_2s_change_m=metrics(trend),positive_change=int(sum(trend>0)),
                correct_sign=int(sum(x>0)),raw_over_threshold=int(sum(raw>TH)))
    p.src.save_json(HOME/'magnitude.json',report)
    print(report)


if __name__=='__main__':main()
