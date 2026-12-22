"""Produce reproducible public counts. Private artifacts stay in the local cache."""
import json
from pathlib import Path
import numpy as np
from .station_check import coverage
from .station_files import SITES
from .importer import ROOT
from .split import partition
from .transfer_train import hashfile

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text('utf8'))


def errors(model):
    n=model['5m']['n']
    count=model['5m']['hits']
    z=model['zone']['hits']
    m=model['unresolved']
    if not 0<=model['3m']['hits']<=count<=z<=n-m<=n:
        raise ValueError('Invalid nested counts')
    return dict(missing=m,wrong_zone=n-z-m,correct_zone_over5=z-count,hit=count)


def combined(results):
    totals={}
    for kind in ['frozen','adapted']:
        models=[r['test']['models'][kind] for r in results]
        n=sum(m['5m']['n'] for m in models)
        totals[kind]={}
        for key in ['zone','3m','5m']:
            hits=sum(m[key]['hits'] for m in models)
            totals[kind][key]=dict(n=n,hits=hits,pct=100.*hits/n)
    totals['change_pp']={k:totals['adapted'][k]['pct']-totals['frozen'][k]['pct'] for k in totals['frozen']}
    return totals


def station(site):
    schema=read(site+'-schema')
    n=SITES[site][1]
    if schema['points']!=n or schema['regions']!=11 or schema['files_by_size']!={'200':n,'25':n}:
        raise ValueError('Inspect the official station grid')
    if n*225!=schema['scans']+schema['repeated_rows'] or schema['extra_sensor_fields']:
        raise ValueError('Check all input fields and duplicates')
    with np.load(ROOT/(site+'.npz'),allow_pickle=False) as f:
        d={k:f[k] for k in ('pid','day','points','sig','device','rss_ptr')}
    checks=read(site+'-interface')
    if checks['script']!=hashfile(HERE/'station_check.py') or checks['replayed']!=96:
        raise ValueError('Missing interface test')
    retrieval=read(site+'-coverage')
    if retrieval['code']!=hashfile(HERE/'coverage.py'):
        raise ValueError('Changed candidate audit')
    studies={}
    for protocol in ('day','space','device'):
        result=read(site+'-'+protocol)
        tr,va,te,split=partition(d,protocol)
        if result['split']!=split or result.pop('schema')!=schema:
            raise ValueError('Unmatched partitions')
        if hashfile(ROOT/f'{site}-{protocol}.joblib')!=result['weights_sha256']:
            raise ValueError('Wrong station model')
        if protocol=='day' and checks['model']!=result['weights_sha256']:
            raise ValueError('Interface did not use the same model')
        result['coverage']={name:coverage(d,tr,i) for name,i in zip(('train','val','test'),(tr,va,te))}
        test=result['test']['models']
        for key,model in test.items():
            if model['5m']['n']!=len(te):
                raise ValueError('Incomplete test')
            for r in ('zone','3m','5m'):
                if test['frozen'][r]['hits']+model[r]['gained']-model[r]['lost']!=model[r]['hits']:
                    raise ValueError('Pairing error')
        result['breakdown_5m']={k:errors(test[k]) for k in ('frozen','adapted')}
        alternative=read(f'{site}-{protocol}-regions')
        if alternative['split']!=split or retrieval[protocol]['split']!=split:
            raise ValueError('Different alternative test rows')
        if alternative['model']!=hashfile(ROOT/f'{site}-{protocol}-regions.joblib') or (
                alternative['code']!=hashfile(HERE/'regions.py')):
            raise ValueError('Different tree model')
        stats=retrieval[protocol]['stats']
        if stats['scans']!=len(te) or stats['true_zone_retrieved']<test['adapted']['zone']['hits']:
            raise ValueError('Candidate upper bound violation')
        if alternative['test']['n']!=len(te) or alternative['val']['n']!=len(va):
            raise ValueError('Incomplete tree evaluation')
        result['retrieval']=stats
        result['region_experiment']=alternative
        studies[protocol]=result
    files={k:hashfile(ROOT/f'{site}-{k}.zip') for k in ('TL','VL')}
    return dict(schema=schema,studies=studies,interface=checks,zip_sha256=files)


def report():
    transfer=read('station-transfer')
    if any(v!=hashfile(HERE/(k+'.py')) for k,v in transfer['source_sha256'].items()):
        raise ValueError('Changed sources')
    if transfer['combined_model']!=hashfile(ROOT/'station-pairs.joblib'):
        raise ValueError('Invalid combined scorer')
    stations={site:station(site) for site in SITES}
    for site,v in stations.items():
        if transfer['score_models'][site]!=v['studies']['day']['weights_sha256']:
            raise ValueError('Transferred a different model')
    totals={p:combined([s['studies'][p] for s in stations.values()]) for p in ('day','space','device')}
    baseline=json.loads((HERE/'walking_metrics.json').read_text('utf8'))['primary']['modes']
    for mode,v in transfer['modes'].items():
        for method in ['baseline','local']:
            if v['scores'][method]!=baseline[mode]['scores']['all'][method]:
                raise ValueError('Replayed comparison differs from original')
        if v['exposure']['walks']!=63 or v['scores']['augmented']['references']!=691:
            raise ValueError('IPIN denominator changed')
    return dict(credit='NIA AI Hub 71420 and IPIN development walks',stations=stations,
                totals=totals,transfer=transfer)


if __name__=='__main__':
    output=report()
    dest=HERE/'station_metrics.json'
    dest.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print(dest.name,hashfile(dest))
    for p,a in output['totals'].items():
        print(p,a)
