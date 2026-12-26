"""Error diagnosis only. No reference value enters the frozen learner."""
from zipfile import ZipFile
import numpy as np
from .segments import load,masks,signals,model,first,channels,prior,prep,review,require,run,HERE
from .regress import fit,predict
from threadpoolctl import threadpool_limits

def diagnostic():
    ref=review.read(HERE/'development.json')
    train,_,train_people=load('train')
    reg,med,_=fit(train,train_people,np.ones(len(train_people),bool))
    dev,truth,who=load('validation')
    require(not set(train_people)&set(who),'Subject overlap')
    result=predict(dev,np.ones(len(who),bool),reg,med)[:,2]
    x,y,_,_=masks('train')
    detector,info=model.fit(x,y)
    require(info['weights']==dev['models'][0],'Unmatched source')
    examples,_,_,_=masks('validation')
    keys=signals.order('validation')
    counts={'no_candidate':0,'wrong_sign':0,'height_missed':0,'hit':0}
    byphase={}
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Archive')
    with ZipFile(prep.ARCHIVE) as z:
        records=signals.selected(z,keys)
        for i in np.flatnonzero(np.isfinite(dev['y'])):
            target=dev['y'][i]
            if not np.isfinite(result[i]):
                counts['no_candidate']+=1
                continue
            category='wrong_sign' if target*result[i]<0 else ('hit' if abs(target-result[i])<=.9 else 'height_missed')
            counts[category]+=1
            path=records[i]
            a=prep.read_sensor(z,path,4)
            ticks=np.floor((a[:,0]-a[0,0])*4).astype(int)
            received=a[np.searchsorted(ticks,np.arange(1,int(ticks[-1])+1)),0]-a[0,0]
            proposal=model.pairs(examples[i])
            pick=first(proposal,model.predict(detector,[proposal])[0],received,a[-1,0]-a[0,0])
            require(pick is not None,'No first alert')
            np.testing.assert_array_equal(channels(examples[i],pick),dev['x'][i])
            # Last completed bin used by this estimate. Compare to an independent
            # reference channel recorded on the same phone, never to an app floor.
            end=a[0,0]+received[pick[2]-1]
            p=prep.read_sensor(z,path.rsplit('/',1)[0]+'/Barometer.txt',2)
            start=np.median(p[p[:,0]<=p[0,0]+1,1])
            window=p[(p[:,0]>end-1)&(p[:,0]<=end),1]
            key='no_sample'
            if len(window)>=3:
                height=-8434.5*np.log(np.median(window)/start)
                relative=height/target
                key='below_half' if relative<.5 else ('near_endpoint' if abs(height-target)<=.9 else 'other')
            row=byphase.setdefault(key,dict(wrong_sign=0,height_missed=0,hit=0))
            row[category]+=1
    require(counts['hit']==ref['metrics']['tests']['extraTrees']['at90'],'Scoring mismatch')
    require(sum(counts.values())==ref['metrics']['reference'],'Dropped record')
    out=dict(source=review.stamp(HERE/'timing.py'),frozen=review.stamp(HERE/'development.json'),
             fieldVerified=False,analysisOnly=True,counts=counts,pressureByLastBin=byphase)
    run.save(HERE/'timing.json',out)
    print(counts,byphase)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        diagnostic()
