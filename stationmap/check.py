"""Local cross-checks against the existing app. No coordinates are printed or exported."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial import cKDTree
from tracking.filter import filter_path, floor_track
from tracking.train import xy
from .adapter import load_station, _support
from .projection import controls


def rejects(fn):
    try:
        fn()
    except (ValueError, KeyError):
        return
    raise AssertionError("Expected an invalid input to fail")


def native_check(root, name, original, refs):
    # Opt-in executable cross-check on a trusted copy only. No coordinates in
    # command-line arguments, files or logs. Modern Node supports TS directly.
    code = """
        import {readFileSync} from 'node:fs';
        import {stationToGeo, geoToStation} from './src/domain/stationGeo.ts';
        const [name,nodes]=JSON.parse(readFileSync(0,'utf8'));
        const pairs=nodes.map(([x,z,lat,lon])=>{
          const f=stationToGeo(name,x,z), b=geoToStation(name,lat,lon);
          return [f.latitude,f.longitude,b.x,b.z];
        });
        process.stdout.write(JSON.stringify(pairs));
    """
    lines = np.column_stack((original, refs[:,1:3]))
    result = subprocess.run(["node", "--input-type=module", "--eval", code], cwd=root,
        input=json.dumps([name, lines.tolist()]), capture_output=True, text=True, check=True)
    got = np.asarray(json.loads(result.stdout))
    assert np.max(np.abs(got[:, :2]-refs[:,1:3])) < 1e-9
    return np.linalg.norm(got[:,2:]-original, axis=1).max()


def check(root, name, compare_app=False):
    station = load_station(root, name)
    geo = station.geo
    proj = station.projection
    assert set(geo)=={"levels", "heights", "height", "origin", "xyz"}
    assert np.all(np.diff(geo["heights"])>0)
    assert np.all(np.diff(geo["levels"])>0)
    assert geo["height"] == np.median(np.diff(geo["heights"]))
    assert np.isfinite(geo["xyz"]).all()
    if name == "gangnam":
        originals=json.loads((root/'public/position-lab-map.json').read_text(encoding='utf8'))["nodes"]
        original=np.array([n["position"][::2] for n in originals])
        y=np.array([n["position"][1] for n in originals])
    else:
        graph=json.loads((root/'src/data'/(name+'.json')).read_text(encoding='utf8'))
        originals=graph["nodes"]
        original=np.array([[n["x"],n["z"]] for n in originals])
        y=np.array([graph["levels"][n["floor"]] for n in originals])
    ids = [n["id"] for n in originals]
    assert tuple(ids) == station.node_names
    refs = np.array([station.reference(key) for key in ids])
    assert refs.shape == (len(ids),4) and (refs[:,0] == 0).all()
    roundtrip = np.linalg.norm(proj.original_xz(refs[:,1:3])-original, axis=1).max()
    assert roundtrip < 1e-5
    points = controls(root/"src/domain", name)
    error = np.linalg.norm(proj.original_xz(points[:,:2])-points[:,2:], axis=1).max()
    assert error < .008
    local = xy(refs, geo["origin"])
    match = cKDTree(geo["xyz"]).query(np.column_stack((local,y)))[0]
    assert match.max() < 1e-5
    # Increasing longitude and latitude project to east and north respectively.
    origin = geo["origin"]
    control = np.tile(origin, (2,1))
    control[0,1] += .0001
    control[1,0] += .0001
    result = proj.wgs84(proj.original_xz(control))
    assert np.max(abs(result-control))<1e-9
    cloud = _support(proj, origin, np.array([[0,0,0]]),
                     [[[0,0,0],[0,4,0]],[[30,2,0],[30,2,4]]],1.)
    assert (np.linalg.norm(cloud[:,:2],axis=1)<1).sum()==5
    assert not np.any((np.linalg.norm(cloud[:,:2],axis=1)>1)&(np.linalg.norm(cloud[:,:2],axis=1)<25))
    visits = station.references([(0,1),(3,2),(8,1)],{1:ids[0],2:ids[1]})
    assert np.array_equal(visits[[0,2],1:],refs[[0,0],1:])
    rejects(lambda:station.references([(3,1),(0,1)],{1:ids[0]}))
    rejects(lambda:station.references([(0,3)],{1:ids[0]}))
    rejects(lambda:station.reference("missing-node"))
    rejects(lambda:station.reference(ids[0], np.nan))
    rejects(lambda:proj.wgs84([np.nan,0]))
    rejects(lambda:proj.wgs84([proj.radius+1,0]))
    rejects(lambda:proj.original_xz(origin[::-1]))
    # Integration fixtures are synthetic. No GPS, no labels after t0, zero
    # speed. All nominal floors should map to their original output levels.
    for level,h in zip(geo["levels"],geo["heights"]):
        pressure = 1000*np.exp(-(geo["heights"]-h)/8434.5)
        transitions = floor_track({"p":np.r_[1000.,pressure]},geo,level)
        assert np.array_equal(transitions[:,1],geo["levels"])
    t=np.arange(1,6)*.5
    obs={"t":t,"turn":t*0,"p":np.full(len(t)+1,np.nan)}
    path,_ = filter_path({"GNSS":np.empty((0,4))},obs,refs[0],geo,None,count=64,speed=t*0)
    assert np.max(np.linalg.norm(path[:,:2]-local[0],axis=1)) < 1e-6
    assert np.all(path[:,2]==refs[0,3])
    detail = ""
    if compare_app:
        err = native_check(root,name,original,refs)
        assert err < 1e-5
        detail = f" node_vs_native_max_m={err:.8f}"
    print(f"{name} nodes={len(ids)} paths={station.path_count} support={len(geo['xyz'])}"
          f" controls={len(points)} fixture_max_m={error:.6f} roundtrip_max_m={roundtrip:.8f}{detail}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("app_root", type=Path)
    parser.add_argument("--compare-app", action="store_true", help="Execute trusted stationGeo.ts through Node")
    args = parser.parse_args()
    for station in ("gangnam","ddp","wangsimni"):
        check(args.app_root,station,args.compare_app)
    rejects(lambda:load_station(args.app_root,"unknown"))
    print("All map adapter checks passed. This is a coordinate check, not physical positioning accuracy.")
