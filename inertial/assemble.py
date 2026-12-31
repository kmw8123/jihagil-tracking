"""Reassemble the public IPIN relative-window training pack. No raw coordinates."""
import argparse
from pathlib import Path
import numpy as np
from .data import sha, HERE

DATA=HERE.parent/'benchmarks'/'imu'
YEARS=(2018,2022,2025)


def split(path,dest):
    dest.mkdir(parents=True,exist_ok=False)
    with np.load(path,allow_pickle=False) as z:
        target=z['targets']
        offsets=z['offsets']
        if set(target[:,3])!=set(YEARS) or (np.diff(target[:,3])<0).any():
            raise ValueError('Unsupported training order')
        for year in YEARS:
            i=np.flatnonzero(target[:,3]==year)
            s,e=i[0],i[-1]+1
            np.savez_compressed(dest/f'{year}.npz',rows=z['rows'][offsets[s]:offsets[e]],
                                n=np.diff(offsets[s:e+1]),targets=target[s:e])
        np.savez_compressed(dest/'normalization.npz',**{k:z[k] for k in ('mean','std','info','source')})


def assemble(out,src=DATA):
    groups=[]
    for year in YEARS:
        with np.load(src/f'{year}.npz',allow_pickle=False) as z:
            if (z['targets'][:,3]!=year).any() or z['n'].sum()!=len(z['rows']):
                raise ValueError('Wrong interval pack')
            groups.append(dict(z))
    with np.load(src/'normalization.npz',allow_pickle=False) as z:
        pack=dict(z)
    if str(pack['source'])!=sha(HERE/'data.py'):
        raise ValueError('Encoder changed. Regenerate the inputs using inertial.pack.')
    for name in ('rows','n','targets'):
        pack[name]=np.concatenate([g[name] for g in groups])
    pack['offsets']=np.r_[0,np.cumsum(pack.pop('n'))]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f:
        np.savez(f,**pack)
    print(pack['info'],pack['rows'].shape)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--split-pack',type=Path)
    args=cli.parse_args()
    if args.split_pack:split(args.split_pack,args.out)
    else:assemble(args.out)
