"""Write four sealed local forecasts. This module has no full GT reader."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import survey as sv, compare, release, model, seal


def folder(token):
    if len(token)!=64 or any(c not in '0123456789abcdef' for c in token):
        raise ValueError('Bad freeze identifier')
    return sv.LOCAL/('forecasts-'+token)


def target(root,i):
    release.names(i)
    return root/('run-%02d.npz'%i)


def main():
    pinned, token = seal.check()
    home = folder(token)
    sv.private(home)
    manifest = home/'commitment.json'
    if manifest.exists():
        raise ValueError('Forecast already sealed. Verify and score the original.')
    bank = model.train()
    original = model.describe(bank)
    if original!=pinned['model']:
        raise ValueError('Model fingerprint differs from the freeze')
    origin = bank.site.g['origin']
    files = {}
    with sv.data() as archive:
        for i in release.ASSIGNMENT:
            start = release.launch(archive,i,origin)
            blob = release.sensor(archive,i)
            try:
                t,views = model.predict(bank,blob,start)
            except sv.port.Unsupported:
                t = np.empty(0)
                views = {k:np.empty((0,3)) for k in compare.METHODS}
            if set(views)!=set(compare.METHODS):
                raise ValueError('Missing policy')
            for item in views.values():
                compare.profile(item)
            path = target(home,i)
            np.savez(path, t=t, start=start, origin=origin, **views)
            files[path.name] = sv.train.digest(path)
            print('Forecast prepared',len(files),'of',len(release.ASSIGNMENT),flush=True)
    if seal.check()[1]!=token or original!=model.describe(bank):
        raise ValueError('Changed prediction state')
    sv.train.dump(manifest,dict(files=files,seal=token))
    print('Forecast commitment',sv.train.digest(manifest))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
