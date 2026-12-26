"""Participant-held-out mining. No validation participant is eligible for training."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from lift_walk import stairs
from .vectors import review,raw,require,HERE,digest,signals
from .components import inputs

def separate(y,tick):
    # Offline TRAINING filter only. No adjacent lift or stair in either direction.
    ok=(tick>=200)&(tick+200<len(y))&(y[tick]==1)
    cs=np.r_[0,np.cumsum(y>1)]
    j=tick[ok]
    ok[ok]=cs[j+201]==cs[j-200]
    return ok

def matrix(table):
    X=[];Y=[];eligible=[];sample=[];people=[]
    for person,k,v,y,t in table:
        label=np.where(y[t]==2,1,np.where(y[t]==3,2,0))
        X.append(v)
        Y.append(label)
        eligible.append(separate(y,t))
        sample.append((label!=0)|(np.arange(len(t))%6==0))
        people.append(np.repeat(person,len(t)))
    return np.vstack(X),np.concatenate(Y),np.concatenate(people),np.concatenate(eligible),np.concatenate(sample)

def train_arrays(X,y,users,which):
    g=users[which];label=y[which]
    weights=np.zeros(len(label))
    for c in range(3):
        ok=label==c
        names,inv,size=np.unique(g[ok],return_inverse=True,return_counts=True)
        require(len(names)>1,'Single person')
        weights[ok]=1/size[inv]/len(names)
    np.testing.assert_allclose(np.bincount(label,weights=weights),np.ones(3))
    return X[which],label,weights*len(label)/3.

def folds(people):
    names=np.unique(people)
    require(len(names)==20,'Training only')
    for i in range(4):
        held=np.isin(people,names[i::4])
        require(len(np.unique(people[held]))==5 and len(np.unique(people[~held]))==15,'Person split')
        yield held

def hard_negatives(X,y,people,candidate,initial):
    taken=np.zeros(len(y),bool)
    visited=np.zeros(len(y),int)
    stats=[]
    for k,held in enumerate(folds(people)):
        x,t,w=train_arrays(X[:,:82],y,people,~held&initial)
        clf=ExtraTreesClassifier(n_estimators=48,max_depth=16,min_samples_leaf=3,
                        max_features=.4,random_state=261226,n_jobs=2)
        clf.fit(x,t,sample_weight=w)
        which=held&candidate
        require(not set(people[which])&set(people[~held&initial]),'Person leakage')
        p=np.round(clf.predict_proba(X[which,:82]),10)
        taken[which]=p[:,1:].max(1)>=.40
        visited[which]+=1
        stats.append(dict(heldUsers=5,eligible=int(which.sum()),selected=int(taken[which].sum()),
                       additional=int(sum(taken[which]&~initial[which]))))
        print('OOF',k+1,stats[-1],flush=True)
    require(np.array_equal(visited,candidate.astype(int)) and np.all(y[taken]==0),'Selection')
    return taken,stats

def fit():
    rows,xyz,sha=signals('train')
    table,signature=inputs(rows,xyz,'train',sha)
    X,y,people,eligible,initial=matrix(table)
    chosen,reports=hard_negatives(X,y,people,eligible,initial)
    models={};records={}
    for prefix,mask in [('original',initial),('expanded',initial|chosen)]:
        d=train_arrays(X,y,people,mask)
        for cols,kind in [(82,'norm'),(172,'axes')]:
            label=prefix+'_'+kind
            m,r=stairs.fit(d,cols)
            models[label]=m
            records[label]=r
            if label=='original_norm':
                require(r==review.read(raw.HERE/'freeze.json')['models'][1],'Original fit changed')
            print(label,r['examples'],flush=True)
    stats=dict(source=sha,inputs=signature,models=records,trainingOnly=True,
        users=len(set(people)),recordings=len(rows),streamChecks=3*len(table),folds=reports,
        quietWalk=int(eligible.sum()),selected=int(chosen.sum()),additional=int((chosen&~initial).sum()),
        selectedPeople=len(set(people[chosen])),selectionDigest=digest(chosen))
    return models,stats,set(people)
