"""Reconstitute only the unlabeled brake display verified against the follow-up signature."""
import numpy as np
from threadpoolctl import threadpool_limits
from local_likelihood import recovery
from . import cache,stamp,read,save,check,LOCAL


def version():
    return stamp('receiver.py ../local_likelihood/recovery.py ../local_likelihood/recovery.json '
                 '../local_likelihood/freeze.json ../local_likelihood/replay.py inputs.json cache.py')


def main():
    src=version()
    doc=read('../local_likelihood/recovery')
    recovery.verify(doc)
    rows,info,sig=recovery.prepare()
    check(sig==doc['signature'],'Unverified recovery')
    files={}
    for (s,i,d,y),(site,j,w) in zip(rows,cache.rows(),strict=True):
        check((s,i)==(site,j),'Order')
        np.testing.assert_array_equal(w['t'],d['t'])
        np.testing.assert_array_equal(w['origin'],d['origin'])
        np.testing.assert_array_equal(w['protected'],y['protected'])
        f=LOCAL/f'radio-{s}-{i}.npz'
        files[f.name]=cache.bank.store(f,dict(brake=y['brake'],t=d['t'],origin=d['origin']))
    check(len(files)==9 and src==version(),'Unverified replay')
    save('radio',dict(source=src,walks=len(files),signature=sig,index=cache.lock('radio',files)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
