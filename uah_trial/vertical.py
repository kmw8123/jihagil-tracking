"""Causal pressure tracking for a four-level building at two ticks per second.

The reference is local to the current landing. Weather and indoor pressure
offsets can change it during a quiet period. Motion must also have support
in recent windows so a slow drift cannot accumulate into a floor transition.
"""
from collections import deque
from math import isfinite, log

import numpy as np


def predict(pressure, start_level, height, fallback):
    """Predict levels 0..3. Pressure includes one extra launch reading in hPa.

    Height is the survey estimate of metres per level. If the barometer is
    unavailable, use the current fallback level. Re-anchor at the first good
    reading after a gap without inferring displacement across missing data.
    """
    readings = np.asarray(pressure, dtype=float)
    old = np.asarray(fallback, dtype=float)
    if old.ndim != 1 or readings.shape != (len(old)+1,):
        raise ValueError('Expected one launch pressure and one reading per tick')
    if start_level not in (0, 1, 2, 3) or not isfinite(height) or height <= 0.:
        raise ValueError('Invalid initial level or survey height')
    result = np.empty_like(old)
    level = int(start_level)
    origin = None
    raw = deque(maxlen=3)
    history = deque(maxlen=49)  # current tick plus 24 seconds
    anchor = 0.
    direction = count = 0
    for i, p in enumerate(readings):
        live = isfinite(p) and p > 0.
        if not live or origin is None:
            if i and old[i-1] in (0, 1, 2, 3):
                level = int(old[i-1])
            origin = p if live else None
            direction = count = 0
            anchor = 0.
            raw.clear()
            history.clear()
            if not live:
                if i:
                    result[i-1] = level
                continue

        # Use floor units throughout, with the same pressure conversion as
        # recovery.guard. A median rejects isolated impulses at doors.
        raw.append(-8434.5*log(p/origin)/height)
        here = sorted(raw)[len(raw)//2] if len(raw) == 3 else sum(raw)/len(raw)
        history.append(here)
        recent = list(history)
        delta = here-anchor
        sign = 1 if delta > 0. else -1
        excursion = max(sign*(here-z) for z in recent)
        short = max(sign*(here-z) for z in recent[-33:])
        vote = sign if abs(delta) >= .68 and excursion >= .60 and short >= .35 else 0
        count = (count+1 if vote == direction else 1) if vote else 0
        direction = vote
        if count >= 3:
            # Preserve any fractional travel in a continuing multi-storey ride.
            steps = sign*int(abs(delta)+.32)
            new_level = min(3, max(0, level+steps))
            anchor += new_level-level
            level = new_level
            count = 0
        elif not vote and len(history) >= 9:
            # A stable four-second landing plus little net change over 12 s.
            # The longer check avoids fitting the middle of a stair flight.
            quiet = recent[-9:]
            previous = recent[max(0, len(recent)-25)]
            if max(quiet)-min(quiet) < .18 and abs(here-previous) < .25:
                anchor += max(-.02, min(.02, .08*(sorted(quiet)[4]-anchor)))
        if i:
            result[i-1] = level
    return result
