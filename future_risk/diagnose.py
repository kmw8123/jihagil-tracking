"""Post-hoc audit. Targets can only enter after the controller finishes every walk."""
from collections import Counter,defaultdict
import numpy as np
from tracking.train import xy
from history_rank import estimator as est
from . import trees,features as ft,controller as ctrl,stamp,check,save,read
from .evaluate import prior,ev


def forecast(models):
    records=[]
    for site,i,a,view,old,origin in prior.inputs('research'):
        inputs=ft.evidence(a,view,True,np.arange(len(view)))
        _,start=est.segments(a['s'],view,a['v'])
        out={}
        for sec,m in models.items():
            action=ctrl.actions(inputs,m)
            result,counts=ctrl.apply(a['s'],view,a['v'],old,action,sec,m['cutoff'])
            states=conditions(action,m['cutoff'],a['v'],start,sec)
            check(states['issued'].sum()==counts['requests'],'Command count mismatch')
            out[sec]=(action,result,states)
        records.append((site,i,a['t'],a['v'],start,origin,old,inputs[1],inputs[3],out))
    return records


def conditions(action,cutoff,v,start,seconds):
    risk,loc,gain=action
    warn=risk>=cutoff
    positive=warn & (gain>=.05)
    paired=positive & np.r_[False,positive[:-1]]
    agree=paired & np.r_[False,abs(loc[1:]-loc[:-1]-v[1:])<=3.]
    agree &= np.arange(len(start))-start>=2
    issued=np.zeros_like(agree)
    until=-1
    for k in range(len(start)):
        if k==start[k]:
            until=-1
        if k>until and agree[k]:
            issued[k]=True
            until=k+2*seconds
    return dict(warn=warn,positive=positive,paired=paired,agree=agree,issued=issued)


def what_if(candidates,previous,v,j,k,truth):
    # Assume a fresh command at the exact H-second offset, with no later overwrite.
    # This uses the future and the label; it is only an explanation of a recorded miss.
    anchor=candidates.copy()
    point=np.full_like(anchor,previous[j-1],dtype=complex)
    for n in range(j,k+1):
        if n>j:
            anchor=anchor+v[n]
        step=anchor-point
        point+=step*np.minimum(1.,1.5/np.maximum(1.e-8,abs(step)))
    return abs(point-truth)<=5.


def explain(row):
    site,i,t,v,start,origin,old,opt,valid,out=row
    y=ev.truth(site,i)
    group='multi' if (np.diff(y[:,3])!=0).any() else 'single'
    labels=xy(y[1:],origin)
    control=ev.evaluate(t,old,y,origin)
    for sec,(action,path,states) in out.items():
        after=ev.evaluate(t,path,y,origin)
        end,when=ft.align(t,y[1:,0],sec)
        for n,(j,k) in enumerate(zip(when,end,strict=True)):
            if control[n,1]!=1:
                continue
            miss=control[n,0]>5.
            hit=after[n,0]<=5.
            transition='rescued' if miss and hit else 'harmed' if not miss and not hit else 'unchanged'
            stat=Counter(n=1,**{transition:1})
            if j>=0:
                for key,active in states.items():
                    stat[key]+=int(active[j])
                stat['command_in_window']+=int(states['issued'][j:k+1].any())
            if j>0 and valid[j,0] and j>=start[k]:
                target=complex(*labels[n])
                candidates=np.r_[action[1][j],opt[j][valid[j]]]
                could=what_if(candidates,est.coord(old),v,j,k,target)
                stat['eligible']+=1
                stat['some_candidate']+=int(could[1:].any())
                stat['chosen_candidate']+=int(could[0])
                if states['warn'][j]:
                    stat['warn_eligible']+=1
                    stat['warn_some']+=int(could[1:].any())
                    stat['warn_chosen']+=int(could[0])
                    stat['warn_chosen_bad']+=int(not could[0])
            yield sec,group,'miss' if miss else 'ok',stat


def main():
    src=stamp('diagnose.py evaluate.py controller.py features.py trees.py result-research.json '
              'weights-research.json ../tracking/train.py ../history_rank/estimator.py')
    rows=forecast(trees.load('research'))
    result=read('result-research')['groups']
    stats=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for row in rows:
        for sec,key,kind,n in explain(row):
            stats[sec][key][kind].update(n)
    for sec in stats:
        for group,part in stats[sec].items():
            alert=result[group]['alerts'][str(sec)]['previous']
            pair=result[group]['delta']['warn'+str(sec)]['5']
            bad,ok=part['miss'],part['ok']
            check(bad['warn']==alert['hit'] and ok['warn']==alert['false'] and bad['n']==alert['miss']
                  and bad['n']+ok['n']==alert['same'] and bad['rescued']==pair['gain']
                  and ok['harmed']==pair['loss'],'Replay counts changed')
        print(sec,stats[sec]['multi']['miss'],stats[sec]['multi']['ok'],flush=True)
    check(src==stamp(' '.join(src)),'Inputs changed')
    save('diagnosis',dict(source=src,summary=stats))


if __name__=='__main__':
    main()
