"""Training display proxy from held-route field predictions. No raw RF and no dev labels."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_bank.controller import steer,smooth
from causal_audit.isolated import isolated
from motion_bank.prepare import cache
from stride_field.records import get,manifest,hashfile,N,YEARS
from .crossfit import OUT


def file(year,i):
    if year not in YEARS or i not in range(N[year]):
        raise ValueError('Training only')
    return OUT/f'control-{year}-{i}.npz'


def track(year,i,d):
    raw=dict(d,v=d['active'])
    with np.load(cache(year,'train',i),allow_pickle=False) as h:
        target=isolated(raw,h['pts_field'],h['field'])
    screen=smooth(raw,steer(raw,target,'adaptive'))
    return dict(screen=screen,goal=target,take=np.zeros(len(target),bool),
        level=raw['prior'][:,2],active=raw['active'])


def main():
    OUT.mkdir(exist_ok=True)
    inputs=manifest()
    log=dict(code=hashfile(Path(__file__)),files={})
    for year in YEARS:
        for i in range(N[year]):
            d=get((year,'train',i),inputs)
            path=file(year,i)
            np.savez(path,**track(year,i,d))
            log['files'][path.name]=hashfile(path)
        print('motion proxy',year,N[year],flush=True)
    if len(log['files'])!=311 or hashfile(Path(__file__))!=log['code']:
        raise ValueError('Incomplete proxy')
    (OUT/'proxy.json').write_text(json.dumps(log,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
