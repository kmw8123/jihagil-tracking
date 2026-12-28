"""After sealing only. Survey geometry cannot set the live filter height."""
import numpy as np

from perfloc_track import marks,raw
from .raw_stream import HERE,play,read,store


def evaluate():
    lock=read(HERE/'lock.json')
    if read(HERE/'results.json')['scoring']!=play.digest(HERE/'score.py'):
        raise ValueError('Missing sealed comparison')
    source=np.concatenate([np.diff(marks.labels('AS5',d)[:,3]) for d in raw.DEVICES])
    h=np.abs(source[np.abs(source)>=2.5])
    if len(h)!=24:
        raise ValueError('Unexpected intervals')
    shorter={s['key']:int((h<s['minHeight']-.35).sum()) for s in lock['geometry']}
    return dict(scoreOnly=True,measurements=len(h),belowMinMinusTolerance=shorter,
                countsByRoundedMagnitude={f'{v:.2f}':int(n) for v,n in
                                           zip(*np.unique(h.round(2),return_counts=True))},
                script=play.digest(HERE/'bounds.py'),source=play.digest(HERE/'results.json'))


if __name__=='__main__':
    report=evaluate()
    store('bounds.json',report)
    print(report['belowMinMinusTolerance'])
