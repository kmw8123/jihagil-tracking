"""Read-only error attribution. Never imported by inference functions."""
import numpy as np, json
from .cache import record,slots,files,HERE,load_geo
from .score import tables
from tracking.evaluate import evaluate
from tracking.source import dump,ROOT

def error_counts(j,q,y):
    raw,o,d,start,a,b=q
    stamped=np.searchsorted(d['t'],y[1:,0],side='right')-1
    visits=b[stamped,2]
    previously=np.r_[y[0,3],visits[:-1]]
    mismatch=visits!=y[1:,3]
    previous_error=np.r_[False,mismatch[:-1]]
    reported=visits-previously
    delta=np.diff(y[:,3])
    changes=delta!=0
    duration=y[1:,0]-start[0]
    scores=evaluate(d['t'],b,y,load_geo(j[0])['origin'])
    return dict(count=len(scores),seconds=round(float(duration[-1]),1),pressure=bool(np.isfinite(o['p'][0])),
        data=dict(floor_wrong=int(mismatch.sum()),continuing_floor_error=int((mismatch&previous_error).sum()),
             new_floor_errors=int((mismatch&~previous_error).sum()),
             missed_floor_events=int((changes&(reported==0)).sum()),
             wrong_direction=int(((delta*reported)<0).sum()),
             wrong_size_same_sign=int(((delta*reported>0)&(delta!=reported)).sum()),
             correct_delta=int((changes&(delta==reported)).sum()),
             no_change_but_switched=int((~changes&(reported!=0)).sum()),
             total_change=int(changes.sum()),
             left_known_floor=int((~changes&~previous_error&mismatch).sum()),
             first_wrong_at_transition=int((changes&~previous_error&mismatch).sum())),
        ages={name:tables(scores[mask]) for name,mask in [('a',duration<=10),
          ('b',(duration>10)&(duration<=30)),('c',(duration>30)&(duration<=60)),
          ('d',duration>60)] if mask.any()})

def main():
    summary={}
    for p in ('validation','test'):
        sessions=[]
        for j in slots(p):
            q=record(j);y=np.load(files(j)[1])
            sessions.append(dict(year=j[0],fold=j[2],**error_counts(j,q,y)))
        keys=sessions[0]['data'].keys()
        by={}
        for k in ('all',True,False):
            a=[s for s in sessions if k=='all' or s['pressure']==k]
            by[str(k)]={n:sum(s['data'][n] for s in a) for n in keys}
        ages={}
        for bin in ('a','b','c','d'):
            ages[bin]={k:sum(s['ages'][bin][k] for s in sessions if bin in s['ages'])
                 for k in ('references','xy_count','floor_count','pass5')}
        summary[p]=dict(events=by,ages=ages,records=sessions)
        print(p,by['all'],by['False'],ages,flush=True)
    cmp=json.loads((ROOT/'compass/test.json').read_text())
    denom=sum(e['references'] for e in summary['test']['ages'].values())
    rate=sum(cmp[key][cmp['selected']]['pct5']*summary['test']['ages'][a]['references']/denom
             for key,a in zip(('0_10','10_30','30_60','60_plus'),'abcd'))
    summary['indoor24_adjusted_for_ipin_age_only_pct']=rate
    print('descriptive age reweighting',rate)
    dump(HERE/'audit.json',summary)
if __name__=='__main__':main()
