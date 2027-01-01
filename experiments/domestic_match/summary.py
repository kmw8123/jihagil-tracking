"""Emit aggregate tables only. Overlapping folds are diagnostics, not extra walks."""
import json
from pathlib import Path
import sys

from .tracker import CONTROL, DEFAULT, MODES


def summarize(root):
    trials = [json.loads((root/f"scores-{s}.json").read_text(encoding="utf8"))
              for s in (7,17,29,41,53)]
    groups = trials[0]["groups"]
    result = ["# 국내 보행 3m 전후 오차 재생 결과", "",
              "주 비교의 난수 초깃값은 7이다. 변화는 직전 validated 대비 퍼센트포인트다.",
              "오차 평균은 기준 궤적이 있는 시점만 사용했다. 적중률의 분모에는 누락도 포함했다.",
              "반경 3m와 5m는 수평 거리 기준 적중 수다. 개별 세션과 좌표는 포함하지 않는다.", ""]
    scopes = {"level":"평지","all":"전체"}
    display = {"rotation":"역별 순환 8건", "new":"고정 분할 최근 3건", "fixed":"고정 분할 4건"}
    for group, title in display.items():
        result += ["## "+title,"",
                   "| 구간 | 방식 | 적중 / 전체 | 적중률 | 변화 | 회복 / 악화 | 평균 오차 | 반경 3m / 5m | 변경 시점 |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for scope,scope_name in scopes.items():
            for method,s in groups[group][scope].items():
                result.append(f"| {scope_name} | {method} | {s['along3']} / {s['n']} | "
                              f"{s['pct']:.2f}% | {s['change_pp']:+.2f} | {s['gained']} / {s['lost']} | "
                              f"{s['mae']:.3f}m | {s['radial3']} / {s['radial5']} | {s['changed']} |")
        result.append("")
    qualified = [m for m in MODES if all(groups[g][s][m]["change_pp"]>=0
                                          for g in ("rotation","new") for s in scopes)]
    best = max(qualified,key=lambda m:sum(groups["rotation"][s][m]["pct"] for s in scopes))
    if best!=DEFAULT:
        raise ValueError("Review the published default")
    result += ["## 검증 역 교체", "",
               "동일한 8개 기록을 네 번씩 평가한 20개 역 분할이다. 각 행은 분할별 적중 수 차이를 요약한다.",
               "", "| 구간 | 방식 | 개선 | 동일 | 악화 | 순증감 |","|---|---|---:|---:|---:|---:|"]
    for scope,title in scopes.items():
        for m in (*MODES[1:],"selected"):
            delta = [r[scope][m]["along3"]-r[scope][CONTROL]["along3"]
                     for r in trials[0]["splits"].values() if r[scope]]
            result.append(f"| {title} | {m} | {sum(d>0 for d in delta)} | {delta.count(0)} | "
                          f"{sum(d<0 for d in delta)} | {sum(delta):+} |")
    result += ["","## 난수 민감도", "", "각 칸은 동일한 순환 평가에서의 평지 / 전체 적중 수다.","",
               "| 방식 | 7 | 17 | 29 | 41 | 53 | 평균 변화 |","|---|---:|---:|---:|---:|---:|---:|"]
    for m in (CONTROL,"pf","agreement","pf_guard","agreement_guard","stable","selected"):
        series = [t["groups"]["rotation"] for t in trials]
        pairs = [" / ".join(str(row[s][m]["along3"]) for s in scopes) for row in series]
        mean = " / ".join(f"{sum(r[s][m]['change_pp'] for r in series)/len(series):+.2f}" for s in scopes)
        result.append("| "+" | ".join([m,*pairs,mean])+" |")
    return "\n".join(result)+"\n"


if __name__=="__main__":
    print(summarize(Path(sys.argv[1])),end="")
