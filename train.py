"""Re-fit the research heads without a private recording cache."""
import argparse
from pathlib import Path
from lab import read, run, save


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--suite',choices=['all','field','stations','pilot','imu'],default='all')
    cli.add_argument('--jobs',type=int,choices=[1,2,3],default=1)
    cli.add_argument('--archives',type=Path,help='Official IPIN ZIPs. Optional for --suite imu.')
    args=cli.parse_args()
    out=args.out.resolve()
    targets=['stations','field','pilot'] if args.suite=='all' else [args.suite]
    run('datasets.py','verify')
    out.mkdir(parents=True,exist_ok=False)
    if 'stations' in targets:
        run('-m','benchmark.refit','--jobs',str(args.jobs),'--out',out/'stations')
    if 'field' in targets:
        run('-m','real.benchmark','--train','--validation-only','--out',out/'field')
    if 'pilot' in targets:
        run('-m','field_pilot.benchmark','--out',out/'pilot','--validation-only')
    if 'imu' in targets:
        if args.archives:
            run('-m','inertial.import_ipin','--archives',args.archives.resolve(),'--out',out/'records')
            run('-m','inertial.pack',out/'records',out/'train.npz')
        else:
            run('-m','inertial.assemble',out/'train.npz')
        run('-m','inertial.train',out/'train.npz',out/'model','--epochs','15')
        from inertial.verify import verify
        delta=verify(out/'model/epoch-15.npz')
        print(delta)
    save(out,{name:read(out/name) if name!='imu' else delta for name in targets})
    print('OK',out/'result.json')


if __name__=='__main__':
    main()
