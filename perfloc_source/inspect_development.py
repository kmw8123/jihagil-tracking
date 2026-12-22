"""Count allowed channels in the six Four_Phones development scenarios only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from . import reference, sensors


OUTPUT = Path(__file__).with_name('channels.json')
SCENARIOS = tuple(f'AS{i}' for i in range(1, 7))
MODELS = {'lg': 'LG G4', 'nexus': 'Motorola Nexus 6',
          'oneplus': 'OnePlus 2', 'samsung': 'Samsung Galaxy S6'}
CHANNELS = {
    1: 'accel', 2: 'mag', 4: 'gyro', 6: 'pressure', 9: 'gravity', 10: 'linear_accel',
    11: 'rotation', 14: 'mag_uncalibrated', 15: 'game_rotation',
    16: 'gyro_uncalibrated', 20: 'geomagnetic_rotation', 35: 'accel_uncalibrated',
}


def index(z):
    result = {}
    for entry in z.infolist():
        name = entry.filename.lower()
        if not name.endswith('.pbs') or '_sensors_' not in name:
            continue
        parts = name.split('/')
        if (len(parts) != 4 or parts[0] != 'four_phones'
                or parts[1].upper() not in SCENARIOS or parts[2] not in MODELS):
            raise ValueError('Unexpected development sensor path')
        key = parts[1].upper(), MODELS[parts[2]]
        if key in result:
            raise ValueError('Duplicate development stream')
        result[key] = entry
    if set(result) != {(s, m) for s in SCENARIOS for m in MODELS.values()}:
        raise ValueError('Incomplete development sensor archive')
    return result


def count_model(model):
    rows = {}
    with reference.archive() as z:
        streams = index(z)
        for scenario in SCENARIOS:
            # Reading the entire member checks its CRC. No extraction, joins
            # with marks, inspection of other messages or timestamp summaries.
            with z.open(streams[scenario, model]) as src:
                counts = Counter(CHANNELS[e.sensor_type] for e in sensors.iter_events(src.read()))
            if not counts:
                raise ValueError('Empty development sensor stream')
            rows[scenario] = counts
            print(model, scenario, sum(counts.values()), flush=True)
    return model, rows


def summary(counters):
    return {name: counters[name] for name in CHANNELS.values()}


def aggregate(data):
    if (set(data) != set(MODELS.values()) or any(set(v) != set(SCENARIOS) for v in data.values())):
        raise ValueError('Expected four synchronized devices and six scenarios')
    totals = Counter()
    coverage = Counter()
    devices = {}
    scenarios = {s: {} for s in SCENARIOS}
    for model, rows in data.items():
        subtotal = Counter()
        for s, row in rows.items():
            if not row or any(k not in CHANNELS.values() or n <= 0 for k, n in row.items()):
                raise ValueError('Unexpected channel counts')
            scenarios[s][model] = summary(row)
            subtotal.update(row)
            coverage.update(row.keys())
        devices[model] = summary(subtotal)
        totals.update(subtotal)
    return dict(source='NIST PerfLoc Four_Phones development', scenarios=len(SCENARIOS),
                streams=len(data) * len(SCENARIOS), events=sum(totals.values()),
                channel_counts=summary(totals), streams_with_channel=summary(coverage),
                by_device=devices, by_scenario_device=scenarios)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = aggregate(dict(pool.map(count_model, MODELS.values())))
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                      encoding='utf8', newline='\n')
    print(result['streams'], result['events'], result['streams_with_channel'])


if __name__ == '__main__':
    main()
