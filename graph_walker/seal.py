"""Pin the chosen controller and scoring before accessing the last region."""
import json
from hashlib import sha256
from .dev import HERE
from .freeze import digest,frozen
from .follow import NAMES

FILES=("freeze.json","FOLLOW.md","follow.py","follow.json","region-2.json",
       "FINAL.md","seal.py","final.py")


def hashes(files):
    return {p:sha256((HERE/p).read_text(encoding="utf8").encode()).hexdigest() for p in files}


def select(follow):
    a,b=follow["scores"]["1"],follow["scores"]["2"]
    for part in (a,b):
        assert set(part)==set(NAMES)
        assert len({(s["trips"],s["marks"],s["missing"]) for s in part.values()})==1
        assert all(s["fast"]==s["unlinked"]==0 for s in part.values())
    def order(k):
        x,y=a[k],b[k]
        return (min(x["hit5"]/x["marks"],y["hit5"]/y["marks"]),
                x["ends"]+y["ends"],x["hit3"]+y["hit3"])
    choice=max(NAMES,key=order)
    assert choice==follow["choice"]=="agree"
    return choice


def config():
    follow=json.loads((HERE/"follow.json").read_text(encoding="utf8"))
    assert follow["source"]==hashes(follow["source"])
    return dict(choice=select(follow),source=hashes(FILES),test=3,trips=46,
                weights=json.loads((HERE/"freeze.json").read_text(encoding="utf8"))["weights"])


def load():
    if not __debug__:
        raise RuntimeError("enable integrity assertions")
    sealed=json.loads((HERE/"seal.json").read_text(encoding="utf8"))
    assert sealed==config()
    model=frozen()
    assert digest(model)==sealed["weights"]
    return sealed,model


if __name__=="__main__":
    path=HERE/"seal.json"
    obj=config()
    if not path.exists():
        if (HERE/"region-3.json").exists():
            raise RuntimeError("cannot create a seal after evaluation")
        assert digest(frozen())==obj["weights"]
        with path.open('x',encoding="utf8",newline="\n") as out:
            json.dump(obj,out,indent=2,sort_keys=True)
            out.write("\n")
    else:
        load()
    print(obj["choice"],hashes(["seal.json"]))
