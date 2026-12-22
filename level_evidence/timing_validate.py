"""Locked training selection applied once to the same public development walks."""
from . import validate as v
from .timing import lock,update


def main():
    key,configs = v.configure()
    v.verify(v.HERE/'validation_lock.json',v.lock())
    v.verify(v.HERE/'timing_lock.json',lock())
    v.verify(v.HERE/'timing_replay_lock.json',{n:v.checksum(v.HERE/n)
              for n in ('timing_validate.py','timing.json','validation.json')})
    rows = []
    old = v.update
    try:
        v.update = update
        for i,job in enumerate(v.jobs()):
            rows.append(v.score(job,{key:configs[key]}))
            if i%10 == 0:print('timing',i+1,flush=True)
    finally:
        v.update = old
    report = dict(records=len(rows),routes=len({r[3] for r in rows}),selected=key,
                  scores=v.aggregate(rows))
    v.verify(v.HERE/'timing_validation.json',report)


if __name__=='__main__':main()
