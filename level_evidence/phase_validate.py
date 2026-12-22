"""Fixed follow-up experiment using previously trained weights and policies."""
from . import validate as v
from .phase import phase


def update(site,pressure,level,o,x,configs):
    if pressure or site != v.SITE:
        return {key:level.copy() for key in configs}
    return phase(level,o,x,configs)


def main():
    selected,configs = v.configure()
    sig = {n:v.checksum(v.HERE/n) for n in ('phase.py','phase_validate.py','validation.json')}
    v.verify(v.HERE/'validation_lock.json',v.lock())
    v.verify(v.HERE/'phase_lock.json',sig)
    rows = []
    old = v.update
    try:
        v.update = update
        for i,job in enumerate(v.jobs()):
            rows.append(v.score(job,configs))
            if i%10 == 0:print('phase',i+1,flush=True)
    finally:
        v.update = old
    report = dict(records=len(rows),routes=len({r[3] for r in rows}), selected=selected,
                  scores=v.aggregate(rows))
    v.verify(v.HERE/'phase.json',report)


if __name__=='__main__':main()
