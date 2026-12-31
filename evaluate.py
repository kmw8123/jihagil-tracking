"""Reproduce the release, or compare an experiment to it without changing labels."""
import argparse
from pathlib import Path
from lab import ROOT, config, paired, read, run, save


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--suite',choices=['all','stations','field','pilot'],default='all')
    cli.add_argument('--mode',choices=['replay','rescore','candidate'],default='replay')
    cli.add_argument('--config',type=Path,default=ROOT/'configs/baseline.toml')
    cli.add_argument('--trained',type=Path,help='Root produced by train.py')
    cli.add_argument('--site',choices=['gangnam','ddp','wangsimni'])
    cli.add_argument('--jobs',type=int,choices=[1,2,3],default=1)
    a=cli.parse_args()
    targets=['stations','field','pilot'] if a.suite=='all' else [a.suite]
    if a.mode!='replay' and a.suite!='stations':
        cli.error('Use --suite stations for rescore or candidate')
    if a.site and a.suite!='stations':
        cli.error('Use --suite stations for a single station')
    if a.mode=='rescore' and (a.trained or a.config!=cli.get_default('config')):
        cli.error('Rescoring never uses a model')
    if a.config!=cli.get_default('config') and a.mode!='candidate':
        cli.error('Use --mode candidate to change the station model')
    run('datasets.py','verify')
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(suite=a.suite,mode=a.mode)
    if 'stations' in targets:
        from benchmark.evaluate import run as evaluate
        from benchmark.stations import stations
        cfg=config(a.config) if a.mode!='rescore' else {}
        if a.trained:
            cfg['weights']=str(a.trained.resolve()/'stations')
        data=evaluate(out/'stations',a.mode,cfg,[a.site] if a.site else stations,a.jobs)
        report['stations']={site:paired(r) for site,r in data['sites'].items()}
        report['stations']['total']=paired(data['total'])
        print(report['stations'])
    if 'field' in targets:
        extra=['--model',a.trained.resolve()/'field/model'] if a.trained else []
        run('-m','real.benchmark','--out',out/'field',*extra)
        d=read(out/'field')['splits']
        report['field']=scores=d['test']['overall']
        pair=[(scores[k]['axis_hits'],scores[k]['n'],scores[k]['horizontal3'],scores[k]['horizontal5'])
              for k in ('base','population')]
        if pair!=[(237,801,82,176),(242,801,86,171)]:
            raise AssertionError('IPIN regression. Use real.benchmark --model for custom models.')
    if 'pilot' in targets:
        external=['--model',a.trained.resolve()/'pilot/fit.json'] if a.trained else []
        run('-m','field_pilot.benchmark','--out',out/'pilot',*external)
        report['pilot']=read(out/'pilot')
    save(out,report)
    print('OK',out/'result.json')


if __name__=='__main__':
    main()
