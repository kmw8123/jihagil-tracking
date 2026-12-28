"""Post-result, sensor-side diagnosis only. Never read development marker labels."""
from .run import m,frames,play,predict,check,pins,digest,HERE,threadpool_limits,np
from .stream import one,Pair,Second
from collections import defaultdict


def scan(context,msg,start,expected):
    lookup=dict(zip(*msg[0][:2],strict=True))
    runner=Pair(start,True)
    runner.full=Second(start)
    rows=[]
    trace=[]
    for i,c in enumerate(context):
        pending=runner.full.pending
        row,status=one(runner,c,lookup.get(i))
        trace.append(row)
        if status!='released':continue
        when,carried,w,d=pending
        _,step,_,_,slope,gps,*_=c
        gap=abs(carried+step-gps[0])
        scale=np.hypot(np.hypot(w,gps[1]),slope*(d+abs(step)))
        q=(runner.length*slope)**2
        fraction=q/(q+runner.radius**2) if runner.acquired else 1.
        rows.append((lookup[i]-when,gap,scale,gap/scale,fraction))
    np.testing.assert_array_equal(trace,expected[0])
    return rows


def aggregate(items):
    v=np.array(items)
    return dict(n=len(items),below_quarter_radius=int(sum(v[:,3]<.25)),gps_mix_below_tenth=int(sum(v[:,4]<.1)),
                **{k:np.percentile(v[:,j],[25,50,75]).round(4).tolist()
                    for j,k in enumerate(('interval_s','disagreement_m','acceptance_radius_m',
                                        'ratio','gps_branch_mix'))})


def main():
    old=m.p.read(HERE/'development_lock.json')
    check(old['source']==pins(),'Source changed')
    config,tree,slope=m.net()
    geometry,maps=m.p.geometry()
    check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Different maps')
    records=[]
    details=defaultdict(list)
    for site,f in m.src.files(m.src.EVAL):
        w=m.src.view(site,f)
        t=w['t']
        raw=m.model.predict(w,*config)
        msg=m.packet(tree,m.gps(f),t,w['start'],raw)
        chart=m.sm.load_map(site,w['start'])
        obs=m.receive(m.sm.observations(f,chart[2]),t)
        anchors=m.p.registered(geometry[site],chart[1],False)
        x,_=m.recover(t,w['p'],w['start'],raw,obs,anchors)
        context=frames(t,x,set(chart[0]),slope,msg,obs,anchors,np.isfinite(w['p'])&(w['p']>0))
        s=w['start'][3]
        proposal=predict(s,context,msg)
        records.append((f,t,dict(guard=play(s,context,True),repeat=proposal)))
        items=scan(context,msg,s,proposal)
        for name in (site,'all'):details[name].extend(items)
    check(digest(records)==old['proposed'],'Different forecasts')
    data={k:aggregate(rows) for k,rows in details.items()}
    check(data['all']['n']==m.p.read(HERE/'development.json')['overall']['attempts']['released'],'Total')
    m.src.save_json(HERE/'release.json',dict(post_hoc=True,observables=data,source={
        k:m.p.sha(HERE/k) for k in ('development_lock.json','development.json','inspect_release.py')}))
    print(data)


if __name__=='__main__':
    with threadpool_limits(1):main()
