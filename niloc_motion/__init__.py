"""Session-disjoint horizontal tracking on a restricted local training subset."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
LOCAL = Path(os.environ.get("LOCALAPPDATA", Path.home()/".cache"))/"Jihagil"/"niloc_motion"
SITES = ("universityB", "officeC")
PARTS = ("fit", "selection", "internal")
WEIGHTS = HERE.parent/"models"/"ipin2025"/"speed.npz"


def digest(path):
    result = sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            result.update(buf)
    return result.hexdigest()


def write(path, obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    if path.exists():
        if path.read_text("utf-8") != raw:
            raise ValueError("This study is frozen. Create a separate experiment for any change.")
        return
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(raw)


def split(codes):
    # Group the session token before the device suffix, also across buildings.
    groups = {}
    for site, items in codes.items():
        for ordinal, token in enumerate(items, 1):
            group = sha256(("niloc-motion-split-v1/"+token).encode()).hexdigest()
            groups.setdefault(group, []).append((site, ordinal))
    out = {part: [] for part in PARTS}
    for gid, members in groups.items():
        if len(members)>1 or any(k==1 for _, k in members):
            out["fit"].extend((s,k,gid) for s,k in members)
    for site, values in codes.items():
        rest = sorted((gid,items[0][1]) for gid,items in groups.items()
                      if len(items)==1 and items[0][0]==site and items[0][1]!=1)
        n = round(len(values)*.2)
        if not n or len(rest)<2*n:
            raise ValueError("Insufficient independent sessions")
        for j,(gid,k) in enumerate(rest):
            part = "internal" if j<n else "selection" if j<2*n else "fit"
            out[part].append((site,k,gid))
    if sum(map(len,out.values()))!=sum(map(len,codes.values())):
        raise ValueError("Incomplete session assignment")
    return out


def assignment():
    from niloc_source.acquire import targets
    codes = {}
    for site in SITES:
        codes[site] = []
        for row in targets(site):
            token = Path(row["name"]).name.split("_",1)[0]
            if not re.fullmatch("[a-zA-Z][0-9]{4}",token):
                raise ValueError("Unknown session naming")
            codes[site].append(token)
    if list(map(len,codes.values())) != [26,18]:
        raise ValueError("Only the audited B/C training selection is permitted")
    return split(codes)


def prepare():
    if not LOCAL.is_absolute() or LOCAL.resolve()!=LOCAL or LOCAL.is_relative_to(HERE.parent):
        raise ValueError("Keep experiment data outside the repository")
    LOCAL.mkdir(parents=True,exist_ok=True)
    parts = assignment()
    write(LOCAL/"sessions.json",parts)
    meta = dict(assignment_sha256=digest(LOCAL/"sessions.json"),
        split_code=digest(HERE/"__init__.py"), speed_sha256=digest(WEIGHTS),
        groups={p:len({g for _,_,g in parts[p]}) for p in PARTS},
        counts={p:{s:sum(site==s for site,_,_ in parts[p]) for s in SITES} for p in PARTS},
        priority=["maximize within 5m", "maximize within 3m",
                  "minimize mean final drift in m", "minimize mean vector error in m"],
        target="horizontal route from one initial XY only, one causal estimate per second")
    write(HERE/"split.json",meta)
    return parts
