"""GeoFatigue v3.1. Only two official metadata requests; no sensor or subject downloads."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import urllib.request
import xml.etree.ElementTree as ET

DOI = "10.5683/SP3/I0KSNR"
VERSION = "3.1"
ROOT = "https://borealisdata.ca/api/datasets/"
LIST = ROOT + ":persistentId/versions/3.1?persistentId=doi:" + DOI
DDI = ROOT + "export?exporter=ddi&persistentId=doi:" + DOI
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "manifest.json"
SEED = "jihagil-geofatigue-v3.1-participant-20261228"
ROSTER = tuple(f"p{i}" for i in range(40) if i != 15)
# Explicit concurrency in the deposit README. No motion records are used.
COMPANIONS = (("p18","p19"),("p23","p24"),("p32","p33"))
TERRAINS = ("flat", "stairs", "ramp")
FOLDER = "Contextual Data/Contextual Sensing Data"
COLUMNS = set("time gFx gFy gFz ax ay az wx wy wz latitude longitude altitude speed yaw pitch roll".split())
PRESSURE = "P(Pa)"
MAGNETIC = {"Bx(µT)", "By(µT)", "Bz(µT)"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",",":"),
                             ensure_ascii=False).encode("utf8")).hexdigest()


def _initial_partition():
    """For audit only. Do not use these preliminary groups in model development."""
    key = lambda p: sha256((SEED + "|" + p).encode("ascii")).digest()
    ordered = sorted((p for p in ROSTER if p != "p1"), key=key)
    return {"train": ("p1", *ordered[:22]), "validation": tuple(ordered[22:30]),
            "test": tuple(ordered[30:])}


def crossings(split):
    owner = {p:k for k,group in split.items() for p in group}
    return sum(owner[a]!=owner[b] for a,b in COMPANIONS)


def partition():
    """Keep p1 and test fixed. Find the smallest SHA-rank swap joining all pairs."""
    start = _initial_partition()
    check(crossings(start)==1, "Recheck co-walking groups if the roster changes")
    train,valid = start["train"],start["validation"]
    options = []
    for i in range(1,len(train)):
        for j in range(len(valid)):
            candidate = dict(train=(*train[:i],valid[j],*train[i+1:]),
                             validation=(*valid[:j],train[i],*valid[j+1:]),
                             test=start["test"])
            if not crossings(candidate):
                options.append((len(train)+j-i,i,j,candidate))
    check(options,"Cannot separate participants and concurrent walks")
    return min(options,key=lambda row:row[:3])[3]


def split_history():
    before,after = _initial_partition(),partition()
    return dict(previous_sha256=digest(before),concurrent_pairs=len(COMPANIONS),
                cross_split_before=crossings(before),cross_split_after=crossings(after),
                moved=sum(len(set(before[k])-set(after[k])) for k in before),
                test_unchanged=before["test"]==after["test"])


def split_for(participant):
    for name, subjects in partition().items():
        if participant in subjects:
            return name
    raise ValueError("Unknown participant or no smartphone recording")


def parse_filename(name):
    """The numeric suffix is a file index, not a new participant or a verified session."""
    match = re.fullmatch(r"(p(?:0|[1-9][0-9]?))-(flat_ground|ground|ramp|stairs|staris)(?:-([1-5]))?\.(?:tab|csv)",name)
    check(match, "Unexpected motion filename")
    person, kind, suffix = match.groups()
    check(person in ROSTER and (person == "p4") == bool(suffix), "Unexpected group or suffix")
    check(kind != "ground" or person == "p4", "Unexpected ground alias")
    check(kind != "staris" or (person, suffix) == ("p4","5"), "Unknown typo")
    normalized = {"ground":"flat", "flat_ground":"flat", "staris":"stairs"}.get(kind,kind)
    return person, normalized, int(suffix or 1)


@dataclass(frozen=True)
class Entry:
    person: str
    terrain: str
    part: int
    file_id: int
    original_bytes: int
    tab_bytes: int
    columns: tuple[str, ...]


def download(url):
    check(url in (LIST, DDI), "Metadata only")
    with urllib.request.urlopen(url,timeout=40) as response:
        check(response.geturl().startswith(ROOT), "Unexpected metadata host")
        body = response.read(8_000_001)
        check(len(body)<=8_000_000, "Metadata size guard")
        return body


def schema(xml):
    tree=ET.fromstring(xml)
    ids={e.attrib["ID"] for e in tree.findall(".//{*}fileDscr")}
    check(len(ids)==130,"Unexpected tabular inventory")
    fields={i:[] for i in ids}
    for v in tree.findall(".//{*}var"):
        site=v.find("{*}location")
        check(site is not None and site.get("fileid") in fields, "Broken dictionary link")
        fields[site.get("fileid")].append(v.attrib["name"])
    return {k:tuple(v) for k,v in fields.items()}


def inventory(version, fields):
    check(version["datasetPersistentId"]=="doi:"+DOI and version["datasetId"]==1047239 and
          (version["versionNumber"],version["versionMinorNumber"],version["versionState"])==(3,1,"RELEASED"),
          "Unexpected dataset revision")
    files=version["files"]
    check(len(files)==146 and not any(f["restricted"] for f in files), "Metadata availability changed")
    entries=[]
    catalog=[]
    for item in files:
        f=item["dataFile"]
        ident=f["id"]
        name=item["label"]
        check(f["filename"]==name and f["checksum"]["type"]=="MD5", "Unexpected file metadata")
        # The supplied checksum describes the published object, not a locally verified CSV.
        catalog.append((ident,name,f["filesize"],f.get("originalFileName"),f.get("originalFileSize"),
                        f["checksum"]["value"]))
        if item.get("directoryLabel") != FOLDER:
            continue
        check(f["tabularData"] and f["originalFileName"]==name[:-4]+".csv" and
              f["originalFileSize"]>0, "Missing original CSV metadata")
        cols=fields["f"+str(ident)]
        check(COLUMNS <= set(cols) and len(cols)==len(set(cols)), "Missing or duplicate fields")
        entries.append(Entry(*parse_filename(name),ident,f["originalFileSize"],f["filesize"],cols))
    check(len(entries)==len({e.file_id for e in entries})==124, "Unexpected sensor inventory")
    check({e.person for e in entries}==set(ROSTER), "Participant inventory changed")
    expected={(p,k,i) for p in ROSTER for k in TERRAINS for i in range(1,6 if p=="p4" else 2)
              if not (k=="ramp" and p=="p13") and not (k=="flat" and p in {"p19","p24","p29","p32"})}
    check({(e.person,e.terrain,e.part) for e in entries}==expected, "Unexpected task set")
    check({(e.person,e.terrain) for e in entries if PRESSURE not in e.columns}==
          {("p0","stairs"),("p0","flat")}, "Pressure column inventory changed")
    check(len(set(x[0] for x in catalog))==146, "Duplicate ID")
    return entries, digest(sorted(catalog))


def stats(items):
    def counts(rows):
        return dict(files=len(rows),people=len({e.person for e in rows}),
                    original_bytes=sum(e.original_bytes for e in rows),tab_bytes=sum(e.tab_bytes for e in rows))
    def complete(rows):
        return len(set.intersection(*[{e.person for e in rows if e.terrain==k} for k in TERRAINS]))
    with_pressure=[e for e in items if PRESSURE in e.columns]
    return dict(**counts(items),all_terrains=complete(items),all_with_pressure=complete(with_pressure),
                pressure_files=len(with_pressure),
                magnetic_files=sum(MAGNETIC<=set(e.columns) for e in items),
                terrains={k:dict(**counts([e for e in items if e.terrain==k]),
                                 pressure=counts([e for e in with_pressure if e.terrain==k]))
                          for k in TERRAINS})


def report():
    version=json.loads(download(LIST))["data"]
    fields=schema(download(DDI))
    items,hash_list=inventory(version,fields)
    split=partition()
    summaries={s:stats([e for e in items if e.person in p]) for s,p in split.items()}
    check(sum(x["files"] for x in summaries.values())==len(items),"Split drift")
    return dict(doi=DOI,version=VERSION,released=version["releaseTime"],
                catalog_license=version["license"]["name"],readme_license="CC BY-NC-SA 4.0",
                official_files=len(version["files"]),metadata_only=True,field_verified=False,
                values_opened=False,observed_people=len(ROSTER),people_without_smartphone_files=1,
                file_metadata_sha256=hash_list,
                sensor_column_names_sha256=digest(sorted((e.file_id,e.columns) for e in items)),
                seed=SEED,split_sha256=digest(split),split_history=split_history(),
                summary=stats(items),by_split=summaries)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize",action="store_true",help="Create the first aggregate, never overwrite")
    args=parser.parse_args()
    r=report()
    if args.initialize:
        with OUTPUT.open("x",encoding="utf8",newline="\n") as f:
            json.dump(r,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write("\n")
    else:
        check(json.loads(OUTPUT.read_text("utf8"))==r,"Listing or aggregate changed")
    print("GeoFatigue",VERSION,"metadata only",r["summary"]["files"],r["split_sha256"])
    print({s:(v["people"],v["files"],v["all_with_pressure"]) for s,v in r["by_split"].items()})


if __name__=="__main__":
    main()
