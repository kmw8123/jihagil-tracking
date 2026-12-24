"""Plan checks, prediction then annotation-only accounting. No public recordings."""
from hashlib import sha256
from struct import pack

import numpy as np
from field_eval import points, score
from field_ready import audit
from recorder import recording
from stationmap import load_station
from . import check,source,intervals


def signature(file):
    """IMU content, not export ID, labels, arrival latency or ZIP serialization."""
    keys = ('acc','gyro')
    streams = {k:sha256() for k in keys}
    initial = {}
    for z in recording.iter_inputs(file):
        if z.channel in streams:
            rel = z.t_ns-initial.setdefault(z.channel,z.t_ns)
            streams[z.channel].update(pack('<qddd',rel,*z.values))
    return tuple(streams[k].digest() for k in keys) if initial else None


def setup(app,station,order,node_map,survey):
    check(station in points.NAMES,'지원하지 않는 역입니다.')
    nodes,_ = points.catalog(app,station)
    visits = points.read_visits(order,station,nodes)
    table = score.read_table(node_map,station)
    mapping = audit.plan(visits,table)
    data = load_station(app,station)
    if survey is not None:
        labels = score.read_table(survey,station)
        check(set(labels)==set(table),'독립 측량 번호와 방문표 번호가 다릅니다.')
        table = labels
    # Here the first column is a visit index, discarded before any prediction.
    ref = np.asarray([score._reference(data,table,survey is not None,j,k)
                      for j,k in enumerate(mapping.visits)])
    check(np.isin(ref[:,3],data.geo['levels']).all(),'지도에 없는 층 표기가 있습니다.')
    return data,ref,audit.Plan(mapping.visits,tuple(ref[:,3]))


def predict(file,first,reference,geo,model):
    """The existing frozen tracker sees only the first static position and sensors."""
    _,(t0,point) = score._first(file)
    check(point==first,'출발점이 바뀌었습니다.')
    start = reference.copy()
    start[0] = t0
    signals = score.load_signals(file)
    check(set(signals)==set(audit.PRIMARY),'허용되지 않은 센서 입력입니다.')
    t,path = score._predict(signals,start,geo,model)
    return t0,t,path


def after(files,station,ref,p,plan):
    seen = set()
    for f in files:
        token = signature(f)
        if token is not None:
            check(token not in seen,'동일한 관성 기록이 여러 번 포함됐습니다.')
            seen.add(token)
    model = score.load_model()
    frozen = [predict(f,p.visits[0],ref[0],station.geo,model) for f in files]
    book = intervals.Book()
    for f,(t0,t,path) in zip(files,frozen,strict=True):
        annotations = recording.reference_only(f)
        labels = annotations['labels']
        check(tuple(int(x[1]) for x in labels)==p.visits and labels[0][0]/1.e9==t0,
              '측정 도중 기준점이 바뀌었습니다.')
        check(all(str(int(row[1]))==row[1] for row in labels),'기준점 번호는 정수로 표시하세요.')
        tags = intervals.tags(labels,annotations['modes'])
        y = ref.copy()
        y[:,0] = [x[0]/1.e9 for x in labels]
        book.add(t,path,y,station.geo['origin'],tags)
    result = book.finish()
    g = result['groups']
    check(result['all']['n']==plan['marks'] and result['all']['hold5']==plan['start_pass5']
          and {k:v['n'] for k,v in g['floor'].items()}==plan['arrivals_by_floor']
          and g['context']['change']['n']==plan['change'] and
          g['context']['next_same']['n']==plan['next_same'] and
          g['adjacent']['over5']['n']==plan['adjacent_over5'] and
          g['origin']['over5']['n']==plan['origin_over5'],'방문 계획과 평가 분모가 다릅니다.')
    return result


def run(app,station,order,node_map,files=(),*,sessions,survey=None):
    check(type(sessions) is int and sessions>=1,'예정한 보행 횟수를 지정하세요.')
    files = tuple(files)
    raw = (order,node_map,*files) if survey is None else (order,node_map,survey,*files)
    before = tuple(map(audit.fingerprint,raw))
    data,ref,p = setup(app,station,order,node_map,survey)
    plan = intervals.plan(ref,data.geo['origin'],sessions)
    result = dict(source=source(),reference='survey_wgs84' if survey is not None else 'map_node',
                  tracker='field_eval.main',state='planned',plan=plan,submitted=len(files),result=None)
    if files:
        ready = audit.audit(files,p)
        result['capture'] = ready['counts']
        if len(files)!=sessions or ready['counts']['pending_plan']:
            result['state'] = 'review_plan'
        else:
            result['state'] = ready['state']
            result['result'] = after(files,data,ref,p,plan)
            check(result['result']['all']['missing']>=ready['counts']['imu_missing'],
                  '센서 공백을 채점 분모에 반영할 수 없습니다.')
    check(before==tuple(map(audit.fingerprint,raw)) and result['source']==source(),
          '검사 중 파일이 바뀌었습니다.')
    return result
