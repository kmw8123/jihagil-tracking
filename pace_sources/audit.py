"""Rebuild a counts-only assessment from the original approved WU recordings."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from carry import fetch as source
from .wu import DT, EXPECTED, LOCK, _archive_array, _batch, _labels, _local_array, _selected, _update, check

HERE = Path(__file__).resolve().parent
PERIODS = (1, 5, 10, 30)


def stats(values):
    if not len(values):
        return {}
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.round(np.percentile(values, [0, 5, 50, 95, 100]), 5).tolist()))


def windows(b, delta, seconds):
    width = int(seconds / DT)
    count = len(b.t) // width
    sl = slice(0, count * width)
    ok = b.ok[sl].reshape(count, width).all(axis=1)
    dist = b.y[sl].reshape(count, width)[ok].sum(axis=1) * DT
    chord = np.linalg.norm(delta[sl].reshape(count, width, 2)[ok].sum(axis=1), axis=1)
    straight = (dist > 0) & (chord >= .90 * dist)
    return count, dist / seconds, straight


class Group:
    def __init__(self):
        self.people = set()
        self.means = []
        self.count = Counter()
        self.periods = defaultdict(list)

    def add(self, b, delta, person):
        self.people.add(person)
        v = b.y[b.ok]
        stopped = b.x[b.ok, 0] < .14
        self.means.append(v.mean())
        self.count.update(ticks=len(b.t), good=len(v), imuOnly=int(b.imu_ok.sum()),
                          filterStops=int(stopped.sum()),
                          filterStopsAtLeastPoint2=int((stopped & (v >= .20)).sum()),
                          belowPoint45=int((v < .45).sum()))
        for s in PERIODS:
            self.periods[s].append(windows(b, delta, s))

    def finish(self):
        total = {"sessions": len(self.means), "people": len(self.people), **self.count,
                 "sessionMeanMps": stats(self.means), "seconds": {}}
        for s, runs in self.periods.items():
            n = sum(x[0] for x in runs)
            v = np.concatenate([x[1] for x in runs])
            straight = np.concatenate([x[2] for x in runs])
            slow = (v >= .20) & (v < .60)
            total["seconds"][str(s)] = {
                "complete": n, "valid": len(v), "speedMps": stats(v),
                "slow": int(np.sum(slow)), "straight": int(np.sum(straight)),
                "slowStraight": int(np.sum(straight & slow)),
                "slowStraightSessions": sum(int(np.any((a >= .20) & (a < .60) & b)) for _, a, b in runs)}
        return total


def scan(z, split):
    selected = _selected(z, split)
    group = defaultdict(Group)
    person_counts = Counter(row[2] for row in selected)
    people = Counter()
    counts = Counter()
    sensor_hashes = set()
    block_hashes = set()
    digest = sha256()
    gaps, norms, times = [], [], []
    for index, key, person, carry, pace in selected:
        a = _archive_array(z, key)
        local = _local_array(z, index, key)
        check(np.array_equal(a, local, equal_nan=True), 'Source/cache mismatch')
        _update(digest, a)
        imu = np.ascontiguousarray(a[:, 1:7], dtype='<f8')
        sensor_hashes.add(sha256(imu.tobytes()).digest())
        for i in range(0, len(imu) - 799, 800):
            block_hashes.add(sha256(imu[i:i+800].tobytes()).digest())
        b = _batch(a, carry, pace, person_counts[person])
        people[person] += b.weight.sum()
        _, delta, stale, jump, gap = _labels(a[:, 0], a[:, 7:9], b.t)
        d = np.diff(a[:, 0])
        jumps = np.linalg.norm(np.diff(a[:, 7:9], axis=0), axis=1) > .10
        counts.update(
            rows=len(a), opticalRowsMissing=int((~np.isfinite(a[:, 7:9]).all(axis=1)).sum()),
            rawJumps=int(jumps.sum()), imuGapsOver20ms=int((d > .0200001).sum()),
            staleTicks=int(stale.sum()), jumpTicks=int(jump.sum()), gapTicks=int(gap.sum()))
        norms.append(np.median(np.linalg.norm(imu[:, :3], axis=1)))
        gaps.append(d.max())
        times.append(a[-1, 0])
        for name in ("all", pace, carry + "_" + pace):
            group[name].add(b, delta, person)
    check(digest.hexdigest() == LOCK[split], 'Split checksum mismatch')
    check(np.allclose(list(people.values()), 1), 'Participant weights')
    check(len(sensor_hashes) == EXPECTED[split][1], 'Duplicate recording')
    audit = {
        "quality": {**counts, "durationS": round(sum(times), 4),
                    "worstGapMs": round(1000 * max(gaps), 4),
                    "medianAccelerationNorm": stats(norms)},
        "groups": {name: bucket.finish() for name, bucket in sorted(group.items())}}
    return audit, sensor_hashes, block_hashes


def run():
    check(source.ARCHIVE.is_file() and source.ARCHIVE.stat().st_size == source.SIZE and
          source.digest(source.ARCHIVE) == source.DIGEST, 'Unverified local WU archive')
    partitions = source.partition_audit()
    report = {"selectedSplits": list(EXPECTED), "viconManifestOnly": partitions}
    with ZipFile(source.ARCHIVE) as z:
        train, a, x = scan(z, "train")
        val, b, y = scan(z, "val")
    check(a.isdisjoint(b) and x.isdisjoint(y), 'Overlapping IMU samples by file or block')
    report.update(train=train, val=val, duplicateFullSessions=0, duplicateAligned800RowBlocks=0)
    report["source"] = {}
    for f in ("audit.py", "wu.py", "../carry/fetch.py", "../graph_walker/pace.py"):
        report["source"][f] = sha256((HERE / f).read_text("utf8").encode()).hexdigest()
    return report


if __name__ == "__main__":
    doc = run()
    dest = HERE / "results.json"
    if dest.exists():
        check(json.loads(dest.read_text("utf8")) == doc, 'Changed assessment')
    else:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
            f.write("\n")
    for split in EXPECTED:
        print(split, doc[split]["quality"], doc[split]["groups"]["all"])
