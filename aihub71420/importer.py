"""Read only target point files from approved AI Hub 71420 ZIPs locally.

Source: 한국지능정보사회진흥원 AI Hub 71420 실내측위를 위한 융합데이터셋 구축.
Outputs are sensitive local research files. Do not upload the cache or trained maps.
"""
from pathlib import Path
import argparse
from array import array
from collections import Counter
import hashlib
import json
import os
import re
import zipfile

import numpy as np
try:
    from orjson import loads
except ImportError:
    from json import loads

ROOT = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.cache')) / 'Jihagil' / 'aihub71420'
PREFIX = {'eulji_sample': ('A201',),
          'gangnam': tuple(f'D8{i:02d}' for i in range(1,12)),
          'ddp': tuple(f'AF{i:02d}' for i in range(1,12))}
PATTERN = re.compile(r'([A-F][A-F0-9]\d{2})_(-?\d+)_(-?\d+)(?:_[^/]+)?\.json$', re.I)
EXPECTED = {'DATETIME', 'DEVICE', 'PRESSURE', 'GEOMAG', 'WIFI_RSSI_AP_CNT',
            'WIFI_RSSI_AP', 'WIFI_RTT_AP_CNT', 'WIFI_RTT_AP'}


def entries(paths, site):
    for p in sorted(set(Path(p).resolve() for p in paths)):
        if (p.name.lower() == 'sample.zip') != (site == 'eulji_sample'):
            raise ValueError('Keep the small sample separate from station data')
        with zipfile.ZipFile(p) as z:
            for name in sorted(z.namelist()):
                leaf = name.replace('\\', '/').split('/')[-1]
                m = PATTERN.fullmatch(leaf)
                if m and m[1].upper() in PREFIX[site]:
                    yield m, loads(z.read(name))


def prepare(paths, site):
    labels, devices, aps = {}, {}, {}
    ids, day, device, pressure, mag, signature = [], [], [], [], [], []
    rss_ix, rss_val, rss_ptr = array('i'), array('f'), [0]
    rtt_ix, rtt_val, rtt_sd, rtt_ptr = array('i'), array('f'), array('f'), [0]
    seen = set()
    keys, extras, filetypes = Counter(), Counter(), Counter()
    repeated = 0
    for m, p in entries(paths, site):
        coords = p['PNT_COORD']
        code = str(p['USC_CD']).upper()
        x, y = coords['X'], coords['Y']
        if (code, x, y) != (m[1].upper(), int(m[2]), int(m[3])):
            raise ValueError('Check local point coordinates against filenames')
        if len(p['DATA']) != int(p['DATA_CNT']):
            raise ValueError('Point file size disagrees with metadata')
        pid = labels.setdefault((code, x, y), len(labels))
        filetypes[str(len(p['DATA']))] += 1
        keys.update(p.keys())
        for r in p['DATA']:
            extras.update(set(r) - EXPECTED)
            stamp = r['DATETIME']
            dev = devices.setdefault(r['DEVICE'], len(devices))
            # Repeated archives and labels must never increase the score.
            uid = (pid, dev, stamp)
            if uid in seen:
                repeated += 1
                continue
            seen.add(uid)
            ids.append(pid)
            day.append(int(stamp[:8]))
            device.append(dev)
            pressure.append(float(r['PRESSURE'] or 0))
            g = r.get('GEOMAG') or {}
            mag.append([float(g[k]) for k in 'XYZ'] if all(g.get(k) is not None for k in 'XYZ')
                       else [0.,0.,0.])
            obs = {}
            for a in r.get('WIFI_RSSI_AP') or ():
                b = str(a.get('BSSID') or '').strip().lower()
                if b and a.get('RSSI') is not None and -120 <= a['RSSI'] < 0:
                    j = aps.setdefault(b, len(aps))
                    obs[j] = max(obs.get(j, -120), a['RSSI'])
            for j, power in sorted(obs.items()):
                rss_ix.append(j)
                rss_val.append(power)
            rss_ptr.append(len(rss_ix))
            rt = {}
            for a in r.get('WIFI_RTT_AP') or ():
                b = str(a.get('BSSID') or '').strip().lower()
                t = a.get('RTT') or {}
                mm = t.get('DISTANCE_MM')
                sd = t.get('DISTANCE_STDDEV_MM')
                if b and mm and 0 < mm <= 100000 and sd is not None and sd >= 0:
                    rt[aps.setdefault(b, len(aps))] = (mm, sd)
            for j, (mm, sd) in sorted(rt.items()):
                rtt_ix.append(j)
                rtt_val.append(mm / 1000)
                rtt_sd.append(sd / 1000)
            rtt_ptr.append(len(rtt_ix))
            # Content equality independent of filename, point, date, order, or handset.
            content = (sorted(obs.items()), sorted(rt.items()), mag[-1], pressure[-1])
            signature.append(hashlib.blake2b(repr(content).encode(), digest_size=16).digest())
    if not labels:
        raise ValueError('No matching point files')
    zone = {code: i for i, code in enumerate(sorted({a[0] for a in labels}))}
    points = np.array([(zone[c], x, y) for c, x, y in labels], dtype=np.float64)
    info = dict(site=site, regions=len(zone), points=len(labels),
                distinct_xy=len(np.unique(points[:, 1:], axis=0)), files_by_size=dict(filetypes),
                point_fields=sorted(keys), extra_sensor_fields=sorted(extras), scans=len(ids),
                devices=len(devices), days=len(set(day)), repeated_rows=repeated,
                no_rss=int((np.diff(rss_ptr) == 0).sum()),
                with_rtt=int((np.diff(rtt_ptr) > 0).sum()),
                three_rtt=int((np.diff(rtt_ptr) >= 3).sum()))
    ROOT.mkdir(parents=True, exist_ok=True)
    # Salt is local, outside the repository. Neither source names nor MACs are exported.
    salt = os.urandom(32)
    ap_digest = [hashlib.blake2b(b.encode(),key=salt,digest_size=16).digest() for b in aps]
    # Numbered AP slots are just raw local storage. Build feature vocabularies after splitting.
    np.savez(ROOT / f'{site}.npz', points=points, pid=np.array(ids, 'i4'), day=np.array(day, 'i4'),
             device=np.array(device, 'i4'), sig=np.array(signature, 'V16'),
             mag=np.array(mag, 'f4'), pressure=np.array(pressure, 'f4'),
             rss_ix=np.asarray(rss_ix), rss_val=np.asarray(rss_val), rss_ptr=np.array(rss_ptr, 'i4'),
             rtt_ix=np.asarray(rtt_ix), rtt_val=np.asarray(rtt_val), rtt_sd=np.asarray(rtt_sd),
             rtt_ptr=np.array(rtt_ptr, 'i4'), width=len(aps),
             salt=np.frombuffer(salt,dtype='u1'), ap_digest=np.array(ap_digest,dtype='V16'))
    (ROOT / f'{site}-schema.json').write_text(json.dumps(info, indent=2), 'utf8')
    return info


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('site', choices=PREFIX)
    cli.add_argument('paths', nargs='+', type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.paths, args.site), indent=2))
