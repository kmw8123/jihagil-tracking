"""Count only mesh boundaries or folds, not arbitrary face diagonals."""
import numpy as np


def creases(triangles,minimum=5):
    f=np.asarray(triangles,dtype=float)
    if f.ndim!=3 or f.shape[1:]!=(3,3) or not np.isfinite(f).all():
        raise ValueError('triangle soup required')
    norm=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
    lengths=np.linalg.norm(norm,axis=1)
    valid=lengths>1e-9
    if not valid.any():return np.empty((0,2,3))
    norm=norm[valid]/lengths[valid,None]
    verts,inv=np.unique(f[valid].reshape(-1,3).round(5),axis=0,return_inverse=True)
    pairs=inv.reshape(-1,3)[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    keys=np.sort(pairs.astype(np.int64),axis=1)@np.array([len(verts),1],np.int64)
    order=np.argsort(keys)
    _,start,n=np.unique(keys[order],return_index=True,return_counts=True)
    take=n==1
    # Drop non-manifold edges. Exclude even duplicated coplanar edges with
    # opposite face winding. This is for comparing drawings, never collision.
    idx=start[n==2]
    cosines=np.abs((norm[order[idx]//3]*norm[order[idx+1]//3]).sum(1))
    take[n==2]=cosines<np.cos(np.radians(minimum))
    return verts[pairs[order[start[take]]]]
