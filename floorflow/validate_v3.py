"""Fixed-grid model choice. Read validation only. No access to evaluation data."""
import sys,json,itertools,hashlib,os
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from floorflow import train,model,v3
from floors import model as old
import numpy as np

def records():
    for year,y,o in train.data('validation'):
        with np.load(train.CACHE/year/'map.npz',allow_pickle=False) as m:levels=m['levels']
        missing=not np.isfinite(o['p'][0])
        o['p'][:]=np.nan
        o['X'][:,86:]=0
        t=o['t']
        j=np.searchsorted(t,y[1:,0],side='right')-1
        ok=(j>=0)&(y[1:,0]-t[j]<=.501)&o['valid'][j]
        linear=model.linear_prob(o)
        trees=model.probabilities(model.inputs(o),model.network())
        yield year,missing,y,o,j,ok,levels,linear,trees,v3.teacher_prob(o)

def evaluate(rows,options,verify=False):
    groups={}
    for year,missing,y,o,j,ok,levels,linear,trees,teacher in rows:
        if options=='constant':
            path=np.full(len(o['t']),y[0,3])
        elif options=='baseline':
            path=old.decode(linear,o['valid'],y[0,3],levels,**model.baseline()['decision'])
        else:
            cfg=options.copy()
            w=cfg.pop('tree_weight')
            wt=cfg.pop('teacher_weight')
            path=v3.decode((1-wt-w)*linear+wt*teacher+w*trees,o['valid'],y[0,3],levels,o['turn'],**cfg)
            if verify:
                np.testing.assert_array_equal(path,v3.infer({},o,y[0],{'levels':levels},None))
        hit=(path[j]==y[1:,3])&ok
        changed=np.diff(y[:,3])!=0
        jumps=np.flatnonzero(np.diff(np.r_[y[0,3],path]))
        groupset=[year,'all']
        if year!='2022':groupset+=['others']
        elif missing:groupset+=['natural22']
        else:groupset+=['masked22']
        for k in groupset:
            a=groups.setdefault(k,np.zeros(9,int))
            a+=[1,len(hit),hit.sum(),changed.sum(),hit[changed].sum(),len(jumps),
                np.sum(np.diff(jumps)<24),np.sum(~ok),bool(hit[-1])]
    out={}
    for k,value in groups.items():
        n,pts,hits,changes,detected,jumps,rapid,missing,last=map(int,value)
        out[k]={'recordings':n,'references':pts,'hits':hits,'pct':round(100*hits/pts,3),
          'changed':changes,'changed_hits':detected,'changed_pct':round(100*detected/max(1,changes),3),
          'switches':jumps,'switches_within_12s':rapid,'unavailable':missing,'end_hits':last}
    return out

def objective(d):
    def acc(g):return d[g]['hits']/d[g]['references']
    return .5*acc('natural22')+.25*acc('2022')+.15*d['2022']['changed_hits']/d['2022']['changed']+.1*acc('others')

def save(file,obj):
    (HERE/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')

def main():
    items=list(records())
    print(len(items),'records',flush=True)
    out={k:evaluate(items,k) for k in ('constant','baseline')}
    grid=[]
    mix=[(0.,0.),(.2,0.),(.4,0.),(.6,0.),(1.,0.),(.2,.2),(0.,.2)]
    for (wt,w),sec,th,r in itertools.product(mix,(18,22,26),(.55,.65,.75),(1.6,0.)):
        c=dict(teacher_weight=wt,tree_weight=w,duration=sec,threshold=th,repeat=r)
        result=evaluate(items,c)
        grid.append(dict(parameters=c,objective=objective(result),natural=result['natural22']['pct'],
          all22=result['2022']['pct'],change22=result['2022']['changed_pct'],others=result['others']['pct']))
    choice=max(grid,key=lambda r:r['objective'])['parameters']
    save('decision_v3.json',choice)
    v3.decision.cache_clear()
    out['selected']=evaluate(items,choice,True)
    save('validation_v3.json',dict(decision=choice,metrics=out,grid=grid))
    print(choice)
    for k,d in out.items():print(k,d['natural22'],d['2022'],d['others'])
    files=['__init__.py','model.py','train.py','validate_v3.py','v3.py','train_v3.py','teacher_v3.json','PLAN_v3.md','decision_v3.json','trees.json',
           'validation_v3.json','training.json','../floors/linear_2022.json','../floors/model.py','../recovery/guard.py']
    save('lock_v3.json',{k:hashlib.sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in files})

if __name__=='__main__':main()
