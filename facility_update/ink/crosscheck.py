"""Does the original clearance raster repel even the paired stair motifs? No walk inputs."""
from .treads import strong_links, ROOT, sha256, np, json
from ..branches import validate as v


def overlap():
    pts,_=strong_links()
    ref,uv,images=v.controls()
    # Arbitrary common coordinate origin, chosen from the drawing controls only.
    start=ref[0]
    frame,_=v.leg._affine(v.xy(ref,start[1:3]),uv)
    d,_,_=v.drawing(ref,uv,images,start)
    stats=[]
    for k,group in pts.items():
        q=(np.array(list(group.values()))-frame[2])@np.linalg.inv(frame[:2])
        clear=v.sm.wall(d,q[:,0]+1j*q[:,1],k)
        stats.append(dict(count=len(clear),ink=int(sum(clear==0)),penalty=int(sum(clear<.36)),
                          outside=int(sum(clear<0))))
    return dict(floors=stats,has_walk_inputs=False,known_landing=False,source={
         name:sha256((ROOT/name).read_bytes()).hexdigest() for name in
         ('crosscheck.py','treads.json','treads.py','../branches/validate.py','../../unseen_site/static_map.py')})


if __name__=='__main__':
    doc=overlap()
    v.p.src.save_json(ROOT/'overlap.json',doc)
    print(doc['floors'])
