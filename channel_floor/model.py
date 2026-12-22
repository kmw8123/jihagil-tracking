"""IPIN radio floor evidence. Only arrival time, channel frequency and RSS."""
import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(os.getenv("JIHAGIL_DATA", Path(__file__).resolve().parents[1]/"local"))
SITE = ROOT / "2022"
LIFE = 6.0
F = np.r_[np.arange(2412, 2473, 5), 2484, np.arange(5000, 5901, 5)]


def extract(blob):
    """Slice only three numeric fields. Never split or decode the identifier columns."""
    start = 0
    rows = []
    while True:
        i = blob.find(b"WIFI;", start)
        if i < 0:
            break
        start = i + 5
        if i and blob[i-1] != 10:
            continue
        end = blob.find(b"\n", start)
        if end < 0:
            end = len(blob)
        left = blob.find(b";", start, end)
        while end > start and blob[end-1] in (13, 59):
            end -= 1
        j = blob.rfind(b";", start, end)
        k = blob.rfind(b";", start, j)
        if start < left < k < j:
            try:
                t = float(blob[start:left])
                freq = int(blob[k+1:j])
                rss = float(blob[j+1:end])
                if 0 <= t < np.inf and -120 <= rss < 0:
                    rows.append((t, freq, rss))
            except ValueError:
                pass
        start = end + 1
    if not rows:
        return np.empty(0), np.empty((0, len(F)*3))
    t, freq, rss = np.array(rows).T
    c = F.searchsorted(freq)
    keep = F[c.clip(0, len(F)-1)] == freq
    times, ix = np.unique(t[keep], return_inverse=True)
    c, rss = c[keep], rss[keep]
    shape = (len(times), len(F))
    power = np.zeros(shape)
    count = np.zeros(shape)
    strong = np.zeros(shape)
    np.maximum.at(power, (ix, c), rss + 120)
    np.add.at(count, (ix, c), 1)
    np.add.at(strong, (ix, c), rss > -80)
    return times, np.column_stack((power, count, strong))


def cached_obs(z, name, part, i):
    target = SITE/"channel-floor-v1"/f"{part}-{i:03}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as a:
            return a["times"], a["x"]
    times, x = extract(z.read(name))
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, times=times, x=x)
    tmp.replace(target)
    return times, x


def validation_obs(i):
    if not 0 <= i < 24:
        raise IndexError(i)
    target = SITE/"channel-floor-v1"/f"validation-{i:03}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as a:
            return a["times"], a["x"]
    archive = Path(os.getenv("JIHAGIL_ARCHIVE", ROOT/"2022_IPIN_Competition_Track03.zip"))
    with ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if "(validation)/" in n and n.endswith(".txt"))
        return cached_obs(z, names[i], "validation", i)


def records(part):
    if part not in ("train", "validation"):
        raise ValueError("Development partitions only")
    token = "(training)/" if part == "train" else "(validation)/"
    archive = Path(os.getenv("JIHAGIL_ARCHIVE", ROOT/"2022_IPIN_Competition_Track03.zip"))
    with ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if token in n and n.endswith(".txt"))
        assert len(names) == (89 if part == "train" else 24)
        for i, name in enumerate(names):
            with np.load(SITE/part/f"{part}-{i:03}.npz", allow_pickle=False) as data:
                marks = data["POSI"][:, [0, 3]]
                baro = bool(len(data["PRES"]))
            yield cached_obs(z, name, part, i), marks, baro


def fit():
    """Train once on scans bracketed by equal-floor training labels."""
    xx, yy = [], []
    for (t, x), marks, _ in records("train"):
        if len(marks) < 2:
            continue
        k = np.searchsorted(marks[:, 0], t, side="right")
        prev = marks[k-1, 1]
        post = marks[np.minimum(k, len(marks)-1), 1]
        ok = (k > 0) & (k < len(marks)) & (prev == post) & np.isin(prev, [0,1,2])
        xx.append(x[ok])
        yy.append(prev[ok].astype(int))
    x, y = np.vstack(xx), np.concatenate(yy)
    use = (x != 0).any(axis=0)
    model = ExtraTreesClassifier(n_estimators=128, random_state=212,
               min_samples_leaf=3, class_weight="balanced", n_jobs=1)
    model.fit(x[:, use], y)
    if list(model.classes_) != [0,1,2]:
        raise ValueError("Unexpected class mapping")
    return model, use


def predict(clf, obs, t):
    """N x 3. Average the last six seconds of complete scans, no lookahead."""
    times, x = obs
    t = np.asarray(t, dtype=float)
    out = np.full((len(t), 3), np.nan)
    if not len(times):
        return out
    model, use = clf
    prob = model.predict_proba(x[:, use])
    total = np.vstack([np.zeros((1,3)), prob.cumsum(axis=0)])
    left = times.searchsorted(t-LIFE)
    right = times.searchsorted(t, side="right")
    ok = (right > left) & np.isfinite(t)
    out[ok] = (total[right[ok]] - total[left[ok]]) / (right[ok] - left[ok])[:, None]
    return np.clip(out, 0., 1.)


def evaluate(clf):
    tables = {True: np.zeros((3,4), int), False: np.zeros((3,4), int)}
    for obs, marks, baro in records("validation"):
        t = marks[1:,0]
        p = predict(clf, obs, np.floor(t*2)/2)
        y = marks[1:,1].astype(int)
        pred = np.where(np.isfinite(p).all(1), p.argmax(axis=1), 3)
        np.add.at(tables[baro], (y, pred), 1)
    for baro, tab in tables.items():
        print("pressure", baro, tab.tolist(), int(tab.trace()), int(tab.sum()), flush=True)
    return tables


if __name__ == "__main__":
    evaluate(fit())
