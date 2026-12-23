"""Convert relative decision weights for a JavaScript runtime. No model training data required."""
import argparse
from pathlib import Path
import struct
import numpy as np
from . import portable


def pack(mode):
    model=portable.load(mode)
    n=len(model.k)
    fields=np.empty(n,dtype=[('feature','<i4'),('left','<i4'),('right','<i4'),
                             ('threshold','<f8'),('output','<f8',(2,))])
    fields['feature']=np.where(model.left==np.arange(n),-1,model.k)
    fields['left']=model.left
    fields['right']=model.right
    fields['threshold']=model.d
    fields['output']=model.y
    header=struct.pack('<4sIII',b'JHG1',portable.TREES,portable.WIDTH,n)
    return header+model.roots.astype('<i4').tobytes()+fields.tobytes()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('phone','research'))
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    payload=pack(args.mode)
    with args.output.open('xb') as f:
        f.write(payload)
