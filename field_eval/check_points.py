"""Private offline regression for local checkpoint sheets. No route or GPS data."""
import argparse
from html import unescape
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from . import points
from .score import InputError, read_table


def rejects(call):
    try:
        call()
    except InputError:
        return
    raise AssertionError("Invalid field sheet input accepted")


def check(app,folder):
    rejects(lambda:points._destination(points.SOURCE,"gangnam"))
    with tempfile.TemporaryDirectory(prefix="checkpoint-check-") as temp:
        tmp=Path(temp)
        for name in points.NAMES:
            catalogue,extra=points.catalog(app,name)
            assert all(any(p.kind==k for p in catalogue) for k in ("출입구","승강장"))
            assert bool(extra)==(name=="gangnam")
            dest=folder/name
            document=dest/"nodes.json"
            text=document.read_text(encoding="utf8")
            table=read_table(document,name)
            assert set(json.loads(text))=={"station","points"}
            assert table=={i:p.node for i,p in enumerate(catalogue,1)}
            body=unescape((dest/"checkpoints.html").read_text(encoding="utf8"))
            assert body.count('class="add"')==len(catalogue)
            assert all(p.node in body and p.label in body and p.kind in body for p in catalogue+extra)
            assert not {p.node for p in extra}&set(table.values())
            assert not any(k in body for k in ("longitude","latitude","http://","https://"))
            rejects(lambda:points.generate(app,name,folder))
            assert text==document.read_text(encoding="utf8")
            # Verify a deliberate revisit, independent of any physical adjacency.
            order=tmp/"order.csv"
            def fill(entries):
                rows=["station,visit,node_id"]+[f"{name},{seq},{node}" for seq,node in entries]
                order.write_text("\n".join(rows)+"\n",encoding="utf-8-sig")
            a,b=table[1],table[2]
            for bad in ([(1,a)],[(1,a),(1,b)],[(1,a),(3,b)],[(1,a),(2,"")],[(1,a),(2,"missing")]):
                fill(bad)
                rejects(lambda:points.read_visits(order,name,catalogue))
            fill([(1,b),(2,a),(3,b)])
            # Cache the already validated input catalogue for an isolated write.
            with patch.object(points,"catalog",return_value=(catalogue,extra)):
                info=points.generate(app,name,tmp,order)
            assert info["visits"]==3 and info["node_count"]==2
            assert read_table(tmp/name/"nodes.json",name)=={1:b,2:a}
            assert "자동 번호 증가를 끄고" in (tmp/name/"checkpoints.html").read_text(encoding="utf8")
            print(name,"verified",len(table),"nodes",len(extra),"observation-only objects")
    print("Private checklist tests passed")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--app",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    check(args.app,args.out)
