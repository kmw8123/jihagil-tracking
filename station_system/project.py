"""Release decision for the full app menu. A single-site result cannot pass this."""
from pathlib import Path
import argparse,json
from station_trial import evaluate,inventory,parse
from .registry import HERE,require,verify


def load(p):
    return parse(Path(p).read_text('utf-8-sig'))


def decision(inputs=None):
    doc=load(HERE/'coverage.json')
    verify(doc)
    ids=load(HERE/'stations.json')
    report=inventory(ids) if inputs is None else evaluate(ids,**inputs)
    statuses={}
    for sid,r in report['per_station'].items():
        sessions=r['groups'].get('carry_motion',{})
        modes=['hand/walk','pocket/walk','hand/run','pocket/run']
        unmeasured=[k for k in modes if not sessions.get(k,{}).get('references',0)]
        multi=r['groups'].get('transition',{}).get('first',{}).get('references',0)>0
        missing=unmeasured+([] if multi else ['multi_floor'])
        statuses[sid]=dict(status=r['status'],target_met=r['target_met'],joint5_pct=r['joint5_pct'],
                           missing_contexts=missing,references=r['references'])
    return dict(stations=len(ids),stations_met=report['stations_met'],per_station=statuses,
                all_station_scores_met=report['all_stations_met'],
                all_field_contexts_tested=all(not v['missing_contexts'] for v in statuses.values()),
                field_evidence_complete=report['all_stations_met'] and all(not v['missing_contexts']
                      for v in statuses.values()))


def main():
    parser=argparse.ArgumentParser()
    for k in ('plan','survey','predictions','observations','review'):
        parser.add_argument('--'+k,type=Path)
    a=vars(parser.parse_args())
    given={k:load(v) for k,v in a.items() if v is not None}
    require(not given or set(given)>={'plan','survey','predictions','observations'},'Incomplete input')
    print(json.dumps(decision(given or None),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
