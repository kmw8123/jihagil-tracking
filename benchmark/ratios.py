"""Rebuild the IPIN inertial error ratios used in station simulations."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from real import benchmark, odometry, upstream

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "stations"

# Earlier releases retained only the final reference in each 0.5 s tick.
# Restore the two colliding UAH survey markers for this offline calculation.
EXTRA = {
    "2016-184": (7, 300, -30.46723888658058-37.492575999941096j),
    "2016-188": (19, 677, -4.231589266662399+13.740227599447792j),
}
# Frozen train-only bearing coefficients. Receiver availability intervals are
# observations only, without radio IDs, absolute locations or scoring markers.
BEARING = np.array([-0.12458392212456168, -0.15925527511695453, 0.013962725456340695, -0.13893115203185083, -0.19753330571481778, -0.1028650100685091, -0.032975895843953565, -0.14175003312466616, 0.1889357614880741, 0.23449240500193855, -0.028520304394575334, 0.11531217879196069, 0.31860455656042663, 0.19735754824174936, 0.028662301732372022, 0.12324332549381829, -0.35270672455569063, -0.14623853297245745, -0.0005489822644478677, 0.08200502334454973, 0.18154376272665834, 0.16129462764338318, -0.05635782280016477, 0.10096914699553142, 0.1274465005221885, 0.12538643487318293, -0.013256850433534835, 0.048810268626458424, 0.025632581301959327, 0.012056518569677523, -0.0022421265843982755])
AVAILABLE = {
    'CAR-0': [[49, 767], [829, 1003], [1049, 1354], [1534, 1642], [1787, 2315], [2363, 2495], [2577, 2880]],
    'CAR-1': [[62, 206], [697, 930], [1218, 1338], [1350, 1422], [1454, 1796], [2013, 2171], [2172, 2866]],
    'CAR-2': [[87, 666], [681, 759], [791, 857], [871, 946], [1051, 1153], [1209, 1343], [1529, 1589], [1591, 1663], [1887, 2109], [2155, 2400], [2415, 2500], [2596, 2883]],
    'UEX-0': [[1, 351]],
    'UEX-1': [[1, 333]],
    'UEX-10': [[1, 564]],
    'UEX-11': [[1, 513]],
    'UEX-12': [[1, 615]],
    'UEX-13': [[1, 155], [350, 552]],
    'UEX-14': [[1, 561]],
    'UEX-15': [[2, 305], [307, 314]],
    'UEX-16': [[1, 316]],
    'UEX-17': [[1, 351]],
    'UEX-18': [[2, 335]],
    'UEX-19': [[1, 295]],
    'UEX-2': [[1, 339]],
    'UEX-20': [[2, 1647], [1692, 2075]],
    'UEX-21': [[1, 1233], [1310, 1805], [1848, 2241]],
    'UEX-22': [[1, 2204]],
    'UEX-3': [[2, 326]],
    'UEX-4': [[1, 327]],
    'UEX-5': [[5, 115], [169, 499], [528, 560]],
    'UEX-6': [[1, 148], [163, 545]],
    'UEX-7': [[3, 98], [110, 661]],
    'UEX-8': [[2, 77], [109, 491]],
    'UEX-9': [[1, 507]],
    'UJITI-3': [[108, 273], [432, 492], [512, 614], [672, 693]],
    'UJITI-4': [[27, 135], [147, 207], [231, 505], [512, 820]],
    'UJIUB-5': [[77, 141], [390, 678], [732, 792], [852, 994], [1012, 1069]],
    'UJIUB-6': [[96, 156], [217, 318], [386, 447], [481, 804], [909, 1050], [1071, 1120]],
    'UJIUB-7': [[112, 697], [714, 855], [875, 982], [996, 1096], [1197, 1243]],
    'UJIUB-8': [[53, 119], [214, 321], [335, 462], [505, 565], [582, 1046], [1062, 1151]],
}


def donor_path(key, row):
    q = {k: row[k][1:] for k in odometry.CHANNELS}
    q["gyro"] = bool(row["gyro"][0])
    net = upstream.load("speed")
    filt = odometry.smooth(q["phase"], net["alpha"].item() if q["gyro"] else .62)
    q["a"] = q["local"] + np.angle(filt)
    D, C = odometry.features(q)
    b = net["residual"]
    unstable = np.clip(np.abs(D[:, 0])/.38, 0, 1.)
    strength = ema(unstable, .08) if q["gyro"] else np.full(len(D), .5)
    dt = .48*np.tanh((D @ b[:17])/.48)*strength
    ds = .5*(.65*np.tanh((C @ b[17:])/.65))*strength
    angle=q['a']+dt
    speed=np.clip(q['cnn']+ds,0.,3.)
    inc=.5*speed*q['ok']*np.exp(1j*angle)
    dev=q['phase']
    rel=np.exp(1j*(q['local']-angle))
    amp=np.abs(dev)
    spinning=np.minimum(1.,ema(abs(q['spin']),.12)*5)
    bad=np.clip(1.-ema(amp,.12),0.,1.)
    cols=[]
    for a in (.8,.16,.04,.008,.002):
        m=ema(dev,a)*rel
        u=np.clip(np.angle(m),-.85,.85)*np.minimum(1.,np.abs(m)*3)
        cols.extend([u,u*spinning,u*bad,u*np.clip(np.abs(m),0,1)])
    for y in [dt,q['yaw'],np.clip(q['spin'],-.6,.6)]:
        cols.extend([y,ema(y,.1),ema(y,.015)])
    cols.extend([np.clip(q['cnn']-q['mlp'],-.65,.65),np.ones(len(angle))])
    X=np.column_stack(cols)
    X*=((amp>.03)&q['ok']&bool(q['gyro']))[:,None]
    learned = np.cumsum(inc*np.exp(.2j*np.tanh(X @ BEARING/.4)))
    idx = np.maximum.accumulate(np.where(q["ok"], np.arange(len(learned))+1, 0))
    advance = np.diff(np.r_[0j, learned][idx], prepend=0j)
    prior = np.diff(row["raw"])
    mask = np.zeros(len(prior))
    for a, b in AVAILABLE[key]:
        mask[a:b] = 1.
    rate = np.zeros(len(prior))
    for i in range(1, len(rate)):
        rate[i] = rate[i-1] + .2*(mask[i]-rate[i-1])
    return np.r_[0j, np.cumsum(prior + rate*(advance-prior))]


ema = odometry.ema


def rebuild(part, source):
    c = benchmark.Corpus({"train": "train", "valid": "val", "test": "test"}[part], source)
    blocks = {}
    for site, j in c.group:
        if site == "2024":
            continue
        key = c.keys[j]
        number = int(key.split("-")[1]) + (9 if site == "UEX" else 0)
        row = c.ticks[j]
        ix, y, late = c.label(j, row["t"])
        idx, markers = np.r_[0, ix], np.r_[0j, y]
        if key in EXTRA:
            pos, tick, xy = EXTRA[key]
            if idx[pos] != tick:
                raise ValueError("Incompatible UAH marker alignment")
            idx = np.insert(idx, pos, tick)
            markers = np.insert(markers, pos, xy)
        ticks = np.diff(idx)
        delta = np.diff(markers)
        usable = np.diff(np.cumsum(row["ok"])[idx])
        use = ((ticks >= 5) & (ticks <= 240) & (abs(delta) >= 2.) &
               (abs(delta) <= 1.35*ticks) & (usable >= .96*ticks))
        if use.any():
            path = donor_path(key, row) if part == "test" else row["raw"]
            ratio = np.diff(path[idx])[use] / delta[use]
            blocks[f"{site}_{number}"] = np.c_[ticks[use], ratio.real, ratio.imag]
    return dict(sorted(blocks.items(), key=lambda pair: int(pair[0].split("_")[1])))


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out", type=Path, help="optional new directory for rebuilt ratio files")
    cmd.add_argument("--data", type=Path, default=benchmark.DATA)
    args = cmd.parse_args()
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        for part in ("train", "valid", "test"):
            data = rebuild(part, args.data)
            name = part + "-ratios.npz"
            with np.load(ROOT/name, allow_pickle=False) as reference:
                if set(reference.files) != set(data):
                    raise ValueError(f"{part} walk set changed")
                worst = 0.
                for key, values in data.items():
                    old = reference[key]
                    np.testing.assert_array_equal(values[:, 0], old[:, 0])
                    np.testing.assert_allclose(values, old, atol=1e-10, rtol=0, err_msg=key)
                    worst = max(worst, float(np.max(np.abs(values-old))))
            print(part, "walks", len(data), "intervals", sum(map(len, data.values())), "max_abs", worst)
            if args.out:
                np.savez_compressed(args.out/name, **data)


if __name__ == "__main__":
    main()
