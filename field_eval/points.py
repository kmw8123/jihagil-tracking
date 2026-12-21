"""Generate private local checkpoint catalogues and human-confirmed visit sheets."""
import argparse
import csv
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import re
import sys

from stationmap import load_station
from .score import InputError, read_table

NAMES={"gangnam":"강남역","ddp":"동대문역사문화공원역","wangsimni":"왕십리역"}
KINDS={"exit":"출입구","platform":"승강장","lift":"엘리베이터","elevator":"엘리베이터",
       "stairs":"계단","hall":"대합실","junction":"연결 지점","transfer":"환승"}
PRIORITY=("출입구","개찰구 밖","개찰구 안","승강장","대합실","엘리베이터","에스컬레이터","계단","환승","연결 지점")
HEADER=("station","visit","node_id")
SOURCE=Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Point:
    node:str
    label:str
    floor:str
    kind:str


def _file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def catalog(app, station_id):
    app=Path(app)
    station=load_station(app,station_id)
    gangnam=station_id=="gangnam"
    data=_file(app/"public/position-lab-map.json" if gangnam else app/"src/data"/(station_id+".json"))
    gate_ids={e[k] for e in data.get("edges",[]) if e["kind"]=="gate" for k in ("a","b")}
    points=[]
    for n in data["nodes"]:
        node=n["id"]
        floor=n["level"] if gangnam else n["floor"]
        kind=KINDS[n["kind"]]
        if node in gate_ids:
            kind="개찰구 안" if n["paid"] else "개찰구 밖"
        elif n["kind"]=="stairs" and "에스컬레이터" in n["label"]:
            kind="에스컬레이터"
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]*",node) or not n["label"].strip():
            raise InputError("등록 지점의 ID 또는 이름을 확인하세요.")
        points.append(Point(node,n["label"],floor,kind))
    if tuple(p.node for p in points)!=station.node_names or len(points)!=len(set(station.node_names)):
        raise InputError("등록 지점과 지도 변환기의 기준점 목록이 다릅니다.")
    if not gate_ids.issubset(set(station.node_names)):
        raise InputError("개찰구에 연결된 지점이 누락됐습니다.")
    # Gangnam has gate passage objects but no registered gate nodes.
    # Keep objects separate from --node-map and never invent a nearest node.
    extra=[]
    if gangnam:
        gates=_file(app/"public/models/gangnam-isometric-catalog.json")["gatePassages"]
        for gate in gates:
            extra.append(Point(gate["id"],"개찰구 통로",gate["floor"],"현장 대조"))
    # Group by feature only. Source order within a group does not imply adjacency.
    points.sort(key=lambda p:PRIORITY.index(p.kind))
    return points,extra


def read_visits(path,station_id,points):
    by_id={p.node:p for p in points}
    rows={}
    with Path(path).open("r",encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f,strict=True)
        if tuple(next(reader,()))!=HEADER:
            raise InputError("CSV 첫 줄은 station,visit,node_id 형식이어야 합니다.")
        for row in reader:
            if len(row)!=3 or row[0]!=station_id:
                raise InputError("역 또는 지점 입력이 누락되거나 다른 역이 섞였습니다.")
            if not re.fullmatch(r"[1-9][0-9]{0,5}",row[1]):
                raise InputError("방문 순번은 1~999999 정수로 지정하세요.")
            seq=int(row[1])
            if seq in rows:
                raise InputError("같은 방문 순번이 두 번 있습니다.")
            if row[2] not in by_id:
                raise InputError("등록되지 않은 지점 ID가 있습니다.")
            rows[seq]=by_id[row[2]]
    if len(rows)<2 or set(rows)!=set(range(1,len(rows)+1)):
        raise InputError("출발과 도착을 포함해 방문 순번을 1부터 빠짐없이 입력하세요.")
    return [rows[i] for i in range(1,len(rows)+1)]


def _sheets(items,station_id,ordered,extra):
    nums={}
    records=[]
    for seq,p in enumerate(items,1):
        number=nums.setdefault(p.node,len(nums)+1)
        records.append((str(seq) if ordered else "",str(number),p))
    if not 1<=len(nums)<=999999:
        raise InputError("기준점 번호 범위를 확인하세요.")
    revisit=len(items)!=len(nums)
    sheets=[]
    def one_page(rows,appendix=False):
        index=len(sheets)+1
        if appendix:
            tag="개찰구 대조표"
            message="별도 개찰구 통로입니다. 등록 노드가 없어 측정 번호를 부여하지 않습니다."
        elif ordered:
            tag="방문 순번 지정"
            message=("재방문이 있습니다. 자동 번호 증가를 끄고 같은 지점은 기존 번호로 입력하세요."
                     if revisit else "첫 지점에서 측정을 시작하고 각 지점을 지날 때 해당 번호를 표시하세요.")
        else:
            tag="사전답사 목록"
            message="지도 기준 후보입니다. 현장 위치와 대조한 뒤 방문할 지점을 순서대로 선택하세요."
        parts=[]
        for seq,num,p in rows:
            node,kind,name,floor=map(escape,(p.node,p.kind,p.label,p.floor))
            code="지상" if floor=="G" else floor
            select=(f'<button type="button" class="add" data-id="{node}" aria-label="{name} 선택">선택</button>'
                    if not ordered and not appendix else "")
            parts.append(f"""<tr><td class="seq">{seq or "　"}</td><td class="num">{num or "—"}</td>
              <td>{code}</td><td>{kind}</td><td class="desc"><b>{name}</b><small>{node}</small></td>
              <td><span class="check"></span>{select}</td></tr>""")
        sheets.append(f"""<section class="page"><header><div><small>지하길　/　{tag}</small>
          <h1>{NAMES[station_id]}</h1></div><aside>{index:02d} / @COUNT@</aside></header>
          <p>{message}</p><table><colgroup><col style="width:9%"><col style="width:10%">
          <col style="width:9%"><col style="width:17%"><col style="width:42%"><col style="width:13%"></colgroup>
          <thead><tr><th>순번</th><th>번호</th><th>층</th><th>유형</th><th>앱 지점명 · ID</th><th>대조</th></tr></thead>
          <tbody>{"".join(parts)}</tbody></table>
          <footer>□　현장 위치 확인　　　□　번호 확인　　　□　층 확인</footer></section>""")
    for i in range(0,len(records),12):
        one_page(records[i:i+12])
    if not ordered:
        for i in range(0,len(extra),12):
            one_page([("","",p) for p in extra[i:i+12]],True)
    sheet="".join(sheets).replace("@COUNT@",f"{len(sheets):02d}")
    template=Path(__file__).with_name("points_template.html").read_text(encoding="utf8")
    html=(template.replace("@STATION@",station_id).replace("@TITLE@",NAMES[station_id])
          .replace("@ORDERED@","yes" if ordered else "no").replace("@PAGES@",sheet))
    return html,{number:node for node,number in nums.items()}


def _destination(out,station_id):
    root=Path(out).expanduser().resolve()
    if root.is_relative_to(SOURCE) or any((p/".git").exists() for p in (root,*root.parents)):
        raise InputError("내역이 저장소에 포함되지 않도록 Git 밖의 비공개 로컬 폴더를 사용하세요.")
    folder=root/station_id
    if folder.exists() or folder.is_symlink():
        raise InputError("기존 답사 자료를 보호하기 위해 중단했습니다. 비어 있는 새 출력 경로를 지정하세요.")
    return folder


def generate(app,station_id,out,order=None):
    if station_id not in NAMES:
        raise InputError("지원하는 역을 지정하세요.")
    folder=_destination(out,station_id)
    points,lanes=catalog(app,station_id)
    ordered=order is not None
    chosen=read_visits(order,station_id,points) if ordered else points
    html,table=_sheets(chosen,station_id,ordered,lanes)
    doc=json.dumps(dict(station=station_id,points=table),ensure_ascii=False,indent=2)+"\n"
    # Reserve a fresh directory only after all inputs have passed validation.
    # Every output is exclusive-create and no prior recordings are read.
    folder.mkdir(parents=True,exist_ok=False,mode=0o700)
    for name,content in (("nodes.json",doc),("checkpoints.html",html)):
        with (folder/name).open("x",encoding="utf-8",newline="\n") as f:
            f.write(content)
    if read_table(folder/"nodes.json",station_id)!=table:
        raise InputError("출력된 기준점 표의 검증이 실패했습니다.")
    return dict(station=station_id,mode="visits" if ordered else "catalog",
                node_count=len(table),visits=len(chosen) if ordered else None,
                gate_nodes=sum(p.kind.startswith("개찰구") for p in points),
                unnumbered_lanes=0 if ordered else len(lanes))


def main(argv=None):
    parser=argparse.ArgumentParser(description="지도 대조용 번호표와 현장 방문 순번표 만들기")
    parser.add_argument("--app",required=True,help="지하길 PC 앱의 소스 폴더")
    parser.add_argument("--station",required=True,choices=tuple(NAMES))
    parser.add_argument("--out",required=True,help="개인 로컬 폴더. 하위 역 폴더는 새로 생성합니다.")
    parser.add_argument("--order",help="현장 대조 후 지정한 station,visit,node_id CSV")
    args=parser.parse_args(argv)
    try:
        result=generate(args.app,args.station,args.out,args.order)
    except InputError as e:
        print(str(e),file=sys.stderr)
        return 2
    except (ValueError,TypeError,KeyError,OSError,csv.Error):
        print("앱 지도와 순번표 형식, 빈 출력 경로 및 쓰기 권한을 확인하세요.",file=sys.stderr)
        return 2
    print(json.dumps(result,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
