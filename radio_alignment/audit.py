"""Local-only, read-only reconciliation of two station maps. No binding is exported."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np

from stationmap import load_station
from stationmap.projection import _tm, controls
from .geometry import require, floor_guess, read, shapes, platform_cases, assess, Raster

HERE = Path(__file__).resolve().parent
OUT = HERE/'aggregate.json'
SIZES = {'gangnam':(1705,894), 'ddp':(1032,997)}
APP_FILES = ('src/domain/georeference.ts src/domain/stationGeo.ts src/domain/stationGeo.test.ts '
             'src/data/ddp.json src/data/ddpFloors.json research/station-expansion/ddp/graph-registration.json '
             'public/models/gangnam-isometric-catalog.json public/position-lab-map.json '
             'public/models/gangnam-facility-access.json src/data/stationSlopeStairs.json').split()


def hashes(root, names):
    return {n:sha256((root/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in names}


def source():
    return hashes(HERE, ['geometry.py','audit.py','../stationmap/adapter.py','../stationmap/projection.py'])


def match(a,b,tolerance=1.e-6):
    require(a.shape==b.shape and np.allclose(a,b,atol=tolerance,rtol=0,equal_nan=True),
            'Local cache and reconstruction disagree')


def describe(d):
    require(d.ndim==1 and not np.isnan(d).any() and (d>=0).all(),'Invalid distances')
    obs = d[np.isfinite(d)]
    return dict(total=len(d), missing=len(d)-len(obs),
                **{'le'+str(r):int((obs<=r).sum()) for r in (0,1,3,5)},
                **{'p'+str(r):round(float(np.percentile(obs,r)),3) if len(obs) else None
                   for r in (50,90)})


def report(result, mask):
    floor, path, other, outline, v = (result[k][mask] for k in ('floor','path','other','outline','vector'))
    out = dict(surface=describe(floor), path=describe(path), alternate=describe(outline),
               inside_vector=int(v.sum()), raster_disagrees=int(((floor==0)!=v).sum()))
    for r in (1,5):
        a,b = floor<=r, other<=r
        out['layer'+str(r)] = dict(only=int((a & ~b).sum()), both=int((a & b).sum()),
                                   elsewhere=int((~a & b).sum()), neither=int((~a & ~b).sum()),
                                   far_path=int((a & (path>r)).sum()))
    return out


def cross_scores(a, d):
    # Use only training-date summaries, hash intersection in local memory.
    shared, i, j = np.intersect1d(a['ap'],d['keys'],return_indices=True)
    use = np.isin(i,a['ap_id'])
    i,j = i[use],j[use]
    good = (a['count']>=np.maximum(2,.2*a['seen'][a['point_id']])) & (a['mean_db']>-100)
    data = np.full((len(a['local_xy']),len(a['ap'])),-120.,'f4')
    data[a['point_id'][good],a['ap_id'][good]] = a['mean_db'][good]
    def unit(x):
        w = np.clip(x+100,0,75)
        return w/np.maximum(1,np.linalg.norm(w,axis=1,keepdims=True))
    q, k = unit(data[:,i]), unit(d['db'][:,j])
    overlap = (q>0).astype('f4') @ (k>0).astype('f4').T
    score = np.where(overlap>=3,(q@k.T)*np.sqrt(np.minimum(1.,overlap/8.)),0.)
    return len(i),score


def collisions(score):
    require(score.ndim==2 and score.shape[1]>0 and np.isfinite(score).all(), 'Invalid scores')
    chosen = score.max(1)>=.55
    best = score[chosen].argmax(1)
    _,n = np.unique(best,return_counts=True)
    mutual = score.argmax(0)[best] == np.flatnonzero(chosen) if len(best) else []
    return dict(points=len(score), above=len(best), distinct=len(n), mutual=int(np.sum(mutual)),
                largest_group=int(n.max()) if len(n) else 0)


def sectors(root,site,d):
    with np.load(root/(site+'-aihub.npz'),allow_pickle=False) as data:
        a = {k:data[k] for k in ('local_xy','region','seen','point_id','ap','ap_id','count','mean_db')}
    xy = a['local_xy']
    require(len(xy)==SIZES[site][1] and np.isfinite(xy).all(), 'Changed sector count')
    code = a['region']
    require(len(np.unique(np.column_stack([np.unique(code,return_inverse=True)[1],xy]),axis=0))==len(xy),
            'Repeated point in sector')
    shared, scores = cross_scores(a,d)
    _,counts = np.unique(xy,axis=0,return_counts=True)
    out = dict(regions=len(np.unique(code)), points=len(xy), unique_pairs=len(counts),
               reused_rows=int(counts[counts>1].sum()), training_scans=int(a['seen'].sum()),
               shared=shared, matching=collisions(scores), binding_allowed=False)
    old = read(root/'cross.json')[site]
    require(shared==old['training_intersection'],'Shared vocabulary changed')
    checks = [(out['matching'], old['all'])]
    if site=='ddp':
        mask = np.isin(code,['AF%02d'%n for n in range(1,9)])
        out['first_eight'] = collisions(scores[mask])
        checks.append((out['first_eight'],old['AF01_to_AF08']))
    for new,ref in checks:
        require((new['points'],new['above'],new['distinct']) ==
                (ref['points'],ref['above_threshold'],ref['distinct_best']), 'Signal replay changed')
    return out


def projection_check(model, app, data):
    ll = data['source_latlon']
    src = model.projection.original_xz(ll)
    match(src,data['source_xz'])
    match(model.projection.wgs84(src),ll,1.e-8)
    residual = np.linalg.norm(data['tm']-np.column_stack(_tm(ll[:,0],ll[:,1])),axis=1)
    require(residual.max()<.05,'Coordinate convention changed')
    p = controls(app/'src/domain',model.projection.station)
    control = np.linalg.norm(model.projection.original_xz(p[:,:2])-p[:,2:],axis=1)
    return src, dict(max_tm_m=round(float(residual.max()),6), controls=len(p),
                     max_control_m=round(float(control.max()),6))


def audit(app, root, site):
    model = load_station(app,site)
    keys = ('level code source_xz xz source_latlon tm source_distance_floor source_distance_path '
            'distance_floor distance_path registered_floor corrected height keys db').split()
    with np.load(root/(site+'-kisa.npz'),allow_pickle=False) as packed:
        d = {k:packed[k] for k in keys}
    mesh = shapes(app,site)
    codes = d['code']
    require(len(codes)==SIZES[site][0], 'Changed grid count')
    f = np.array([floor_guess(c) for c in codes])
    match(f,d['level'])
    supported = np.isin(f,model.geo['levels'])
    match(supported,d['registered_floor'])
    heights = dict(zip(model.geo['levels'],model.geo['heights'],strict=True))
    match(np.array([heights.get(lev,np.nan) for lev in f]),d['height'])
    src, checks = projection_check(model,app,d)
    out = dict(rows=len(src), no_level=int((~supported).sum()), projection=checks, binding_allowed=False,
               aihub=sectors(root,site,d))
    proposed = src
    if site=='ddp':
        cases, out['fit'] = platform_cases(app,mesh[-2][0],src,codes)
        proposed = cases['candidate']
        variants = {}
        for code in ('AB01','AB02'):
            ix = codes==code
            shape = Raster(mesh[f[ix][0]][0])
            variants[code] = {name:describe(shape.query(p[ix])) for name,p in cases.items()}
            variants[code]['opposed_over_5m'] = int((np.linalg.norm(
                cases['reverse'][ix]-proposed[ix],axis=1)>5.).sum())
        out['alternatives'] = variants
    match(proposed,d['xz'])
    moved = np.linalg.norm(proposed-src,axis=1)
    match(moved>.01,d['corrected'])
    out['changes'] = describe(moved)
    out['codes'] = {str(k): {} for k in np.unique(codes)}
    raw = assess(model,mesh,src,f)
    changed = raw if proposed is src else assess(model,mesh,proposed,f)
    for label,prefix,res in [('source','source_',raw),('candidate','',changed)]:
        for k in ('floor','path'):
            match(res[k], d[prefix+'distance_'+k])
        out[label] = report(res,np.ones(len(src),bool))
        for code, row in out['codes'].items():
            row[label] = report(res,codes==code)
    return out


def verify(doc):
    require(doc['source']==source() and set(doc['stations'])==set(SIZES),'Source or station set changed')
    for site,(n,a) in SIZES.items():
        out = doc['stations'][site]
        require(out['rows']==n and out['aihub']['points']==a and
                out['binding_allowed'] is False and out['aihub']['binding_allowed'] is False,
                'Unverified coordinates cannot be activated')
        for label in ('source','candidate'):
            root = out[label]
            require(root['surface']['total']==n and root['surface']['missing']==out['no_level'],
                    'Dropped rows')
            for area in ('surface','alternate','path'):
                for key in ('total','missing','le0','le1','le3','le5'):
                    require(root[area][key]==sum(v[label][area][key] for v in out['codes'].values()),
                            'Incomplete layer coverage')
            for r in (1,5):
                values = root['layer'+str(r)]
                require(sum(values[k] for k in ('only','both','elsewhere','neither'))==n and
                        values['only']+values['both']==root['surface']['le'+str(r)],
                        'Invalid overlap totals')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--app',type=Path,default=HERE.parents[1]/'station-guide')
    parser.add_argument('--cache',type=Path,default=Path(os.getenv('LOCALAPPDATA',''))/'Jihagil/station-radio-71420')
    cfg = parser.parse_args()
    cv2.setNumThreads(1)
    doc = dict(source=source(), app_source=hashes(cfg.app,APP_FILES),
               stations={site:audit(cfg.app,cfg.cache,site) for site in SIZES})
    verify(doc)
    if OUT.exists():
        require(doc==read(OUT),'Previous aggregate changed')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(doc,stream,allow_nan=False,indent=2)
            stream.write('\n')
    for site,station in doc['stations'].items():
        print(site,{k:v for k,v in station.items() if k!='codes'})


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
