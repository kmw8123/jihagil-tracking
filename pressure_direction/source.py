"""Read fixed training manifests. Never load evaluation files or persist raw windows."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import csv,io,re,json,zipfile
import numpy as np

BASE=Path(__file__).resolve().parent
APP=BASE.parent.parent/'station-guide'
H=APP/'research'/'2026-12-03'/'vertical-generalization'
D=H/'data-discovery'
AICOS='e67174cf0891990408743f46a883b2380545fb6fd8659741c416aa92c96425e7'
def check(ok,reason):
    if not ok: raise ValueError(reason)

def checked(path,digest):
    b=path.read_bytes()
    check(sha256(b).hexdigest()==digest,'Unexpected source or manifest: '+path.name)
    return b

def allowed(path,sig):
    m=json.loads(checked(path,sig))
    train=set(m['participants']['train'])
    check(train=={s for s,v in m['participant_to_split'].items() if v=='train'},'split mapping')
    check(not train.intersection(m['participants']['validation']+m['participants']['final']),'split overlap')
    return train,m

def phone_inventory():
    group,m=allowed(H/'split-manifest.json',AICOS)
    rows=list(csv.DictReader(io.StringIO(checked(D/'aicos-latest-metadata.csv',m['metadata_sha256']).decode('utf-8-sig'))))
    old_test={x['AcquisitionID'].split('/')[0] for x in rows if x['Fold'].strip().lower()=='test'}
    check(len(group)==64 and len(group&old_test)==11,'AICOS split')
    group-=old_test
    inventory=json.loads(checked(D/'aicos-latest-archive-members.json','e36acea9f2b9f5597cf06591a29087cfef20e4e9d21cd5731c314fe33bbc90a7'))
    info={r['name']:r for r in inventory}
    events=defaultdict(list)
    folds={}
    for r in rows:
        sid,act,dev=r['AcquisitionID'].split('/')
        if sid not in group or re.fullmatch(r'W[0-9]+',dev.split('_')[0]):continue
        check(r['Fold'] in '12345' and len(r['Fold'])==1,'blocked fold')
        check(folds.setdefault(sid,int(r['Fold']))==int(r['Fold']),'mixed participant folds')
        base='AICOS-HAR/'+r['AcquisitionID']+'/'
        if base+'Accelerometer.txt' not in info:continue
        events[sid,act].append((base+'Barometer.txt' in info,base+'Gyroscope.txt' in info,base,r['Position_FullName']))
    check(len(events)==1340,'wrong phone count')
    return group,info,events,folds

def phone_streams():
    group,info,events,folds=phone_inventory()
    with zipfile.ZipFile(D/'AICOS-HAR-v1.0.1.zip') as z:
        for (person,key),devices in events.items():
            check(person in group,'not training')
            hasp,hasg,base,pos=max(devices)
            check(base.startswith('AICOS-HAR/'+person+'/'+key+'/'),'phone path')
            def sensor(name,n):
                path=base+name+'.txt'
                if path not in info:return np.empty((0,n))
                meta=z.getinfo(path)
                check(meta.file_size==info[path]['bytes'] and meta.CRC==int(info[path]['crc32'],16),'source mismatch')
                data=z.read(path).strip().replace(b'\r',b'').replace(b'\n',b',')
                x=np.fromstring(data,sep=',').reshape(-1,n)
                x[:,0]*=1e-9
                return x
            a=sensor('Accelerometer',4)
            p=sensor('Barometer',2)
            g=sensor('Gyroscope',4)
            # Delay origin is the start of the recorded segment, not a labelled physical onset.
            t0=min(x[0,0] for x in (a,p,g) if len(x))
            for x in (a,p,g): x[:,0]-=t0
            end=max(x[-1,0] for x in (a,p,g) if len(x))
            kind=key.split('_')[0]
            sign=1 if kind in ('Upstairs','ElevatorUp','RampUp') else -1 if kind in ('Downstairs','ElevatorDown','RampDown') else 0
            carry='pocket' if 'Pocket' in pos else 'hand' if pos in ('Hand','Texting','Holding','LeftHand','RightHand') else 'call' if pos=='Calling' else 'other'
            yield person,folds[person],carry,kind,sign,end,p,a,g

def bins(raw,n,mode,hazards):
    result=np.full(n+1,np.nan)
    if not len(raw):return result
    t=raw[:,0]
    check(np.isfinite(t).all() and np.all(np.diff(t)>=0),'sensor time inversion')
    ids=np.ceil(t*2).astype(int)
    keep=(ids>=1)&(ids<=n)
    tt=t[keep];ids=ids[keep]
    if not len(tt):return result
    ids0,first,num=np.unique(ids,return_index=True,return_counts=True)
    last=first+num-1
    gap=np.diff(tt,prepend=tt[0]);gap[first]=0.
    ok=((num>=2)&(ids0*.5-tt[last]<=.30)&(tt[first]-ids0*.5+.5<=.30)&
        (np.maximum.reduceat(gap,first)<=.30))
    v=raw[keep,1:]
    ok&=np.logical_and.reduceat(np.isfinite(v).all(axis=1),first)
    if mode=='P':
        v=v[:,0]
        ok&=np.minimum.reduceat(v,first)>0
        rank=np.lexsort((v,ids))
        vals=(v[rank[first+(num-1)//2]]+v[rank[first+num//2]])*.5
    else:
        mag=np.linalg.norm(v,axis=1)
        mean2=np.add.reduceat(mag**2,first)/num
        vals=np.sqrt(np.maximum(0,mean2-(np.add.reduceat(mag,first)/num)**2)) if mode=='A' else np.sqrt(mean2)
    for left,right in hazards:ok &= ~((left<=ids0*.5)&(right>ids0*.5-.5))
    result[ids0[ok]]=vals[ok]
    return result
