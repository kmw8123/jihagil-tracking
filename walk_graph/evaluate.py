"""Use measured post-launch marks only after streams and predictions have been generated."""
import sys
from collections import defaultdict,Counter
import numpy as np
from threadpoolctl import threadpool_limits
from moving_grid import after,decision
from moving_grid.evaluate import compare,ev
from . import predict as p,MODES,check,save,read,stamp

PAIRS=(('near','graph'),('raw_near','raw_graph'),('support','graph'),('raw_graph','graph'))


def version(mode):
    return p.version(mode)|stamp('evaluate.py stream-'+mode+'.json ../moving_grid/decision.py '
                                '../moving_grid/evaluate.py ../recorder_channels/evaluate.py '
                                '../tracking/evaluate.py ../paired/score.py ../route_transfer/evaluate.py')


class Grade:
    def __init__(self,mode):
        self.mode=mode
        self.records=defaultdict(list)
        self.masks=defaultdict(list)
        self.groups={}
        self.routes=[]
        self.stats=defaultdict(Counter)
        self.walks=0

    def add(self,site,i,a,out):
        for k,view in out.items():
            if not k.startswith('raw'):
                self.stats[k].update(ev.motion(a['base'],view))
        y=ev.truth(site,i)
        for k,v in out.items():
            self.records[k].append(ev.evaluate(a['t'],v,y,a['origin']))
        change=np.diff(y[:,3])!=0
        self.masks['change'].append(change)
        self.masks['negative'].append(y[1:,3]<0)
        for k,cond in [('single',not change.any()),('multi',change.any()),
                       *[(s,s==site) for s in p.sites(self.mode)]]:
            self.masks[k].append(np.full(len(change),cond))
        if self.mode=='external':
            self.masks['unrepeated_walk'].append(np.full(len(change),site!='CAR'))
            self.masks['no_gyro'].append(np.full(len(change),not bool(a['gyro'])))
        else:
            self.masks['hand_protocol'].append(np.full(len(change),site in ('2018','2019')))
        order=ev.points(y)
        group=self.groups.setdefault((site,min(order,order[::-1])),len(self.groups))
        self.routes.extend([group]*len(change))
        self.walks+=1

    def result(self,pairs):
        n=(9,5,607) if self.mode=='external' else (63,25,691)
        check((self.walks,len(self.groups),len(self.routes))==n,'Unexpected denominator')
        values=compare(self.records,self.masks,self.routes)
        by={k:np.vstack(v) for k,v in self.records.items()}
        comparisons={i+'-'+j:ev.paired(by[i],by[j],np.array(self.routes)) for i,j in pairs}
        return dict(values=values,stats=self.stats,paired=comparisons,mode=self.mode,
                    walks=self.walks,routes=len(self.groups))


def main(mode):
    src=version(mode)
    files=p.ready(mode)
    references=read('../moving_grid/after-'+mode)
    check(references['source']==after.version(mode),'Stale control')
    result=Grade(mode)
    for site,i,data in after.walks(mode):
        a=p.load(mode,site,i,files)
        for key in ('t','base','v','origin'):
            np.testing.assert_array_equal(data[key],a[key])
        old=decision.screen(data,decision.deterministic(data['x']))
        out={k:a[k] for k in ('near','graph','raw_near','raw_graph')}
        result.add(site,i,a,out|dict(prior=a['base'],support=old))
    report=result.result(PAIRS)
    check(all(report['values'][k]==references['values'][k] for k in ('prior','support'))
          and version(mode)==src and files==p.ready(mode),'Different inputs')
    for name,w in report['values'].items():
        r=w['scores']
        print(mode,name,r['pass3'],r['pass5'],r['changes_joint'],r['p90_m'],
              report['stats'].get(name,{}).get('reverse'),flush=True)
    print(report['paired']['near-graph']['5'],flush=True)
    save('results-'+mode,dict(source=src,**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
