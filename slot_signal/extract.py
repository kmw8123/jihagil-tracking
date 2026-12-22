"""Allocate local training slots in first-observation order. No names or addresses on disk."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import numpy as np
from signal_match.extract import records,YEARS,target,ROOT,STORE
from signal_match.train import N,VAL,checksum,verify
from tracking.motion import at
from motion_bank.prepare import save,load

HERE=Path(__file__).resolve().parent
OUT=STORE.parent/'slot_signal01'
RADIO=re.compile(rb'^(WIFI|BLE4);([^\r\n]+)',re.M)


def file(job,kind='radio'):
    yr,split,i=job
    if yr not in YEARS or split not in ('train','validation') or type(i)!=int or not 0<=i<(N if split=='train' else VAL)[yr]:
        raise ValueError('Only development records')
    if kind not in ('radio','prediction','context','shift','dual','smooth'):raise ValueError('Cache scope')
    if OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Keep observations outside source tree')
    return OUT/yr/kind/(f'{split}-{i:03}.npz')


def packets(blob,index,train):
    seen=[0,0]
    rows=[]
    for m in RADIO.finditer(blob):
        k=int(m[1]==b'BLE4')
        fields=m[2].rstrip(b';').split(b';')
        if len(fields)<(4 if k else 5):continue
        try:
            tag=fields[2 if k else 3]
            t=float(fields[0])
            scan=0. if k else float(fields[1])
            db=float(fields[3 if k else -1])
        except (IndexError,ValueError):continue
        if not tag or not -115<db<0 or not (-1.e10<t<1.e10 and -1.e15<scan<1.e15):continue
        seen[k]+=1
        key=(k,tag)
        if train:slot=index.setdefault(key,len(index))
        else:slot=index.get(key)
        if slot is not None:rows.append((t,scan,db,slot,k))
    raw=np.asarray(rows,float).reshape(-1,5)
    return raw[np.argsort(raw[:,0],kind='stable')],seen


def compress(raw,m):
    t,scan,db,slot,kind=raw.T
    age=np.zeros(len(t))
    wifi=kind==0
    if wifi.any() and len(m):
        offset,ok=at(m[:,:2],t[wifi],1.)
        delay=offset[:,0]-scan[wifi]
        age[wifi]=np.where(ok&(scan[wifi]>0)&(delay>=-.5),np.maximum(0.,delay),0.)
    valid=(age<=10.)
    return dict(time=t[valid],age=age[valid].astype('f4'),db=db[valid].astype('f4'),
                source=slot[valid].astype('i4'),kind=kind[valid].astype('i1'))


def one(yr):
    index={}
    summary={}
    for part in ('train','validation'):
        counts=np.zeros((2,3),int)
        n=0
        for i,blob in records(yr,part):
            if i!=n:raise ValueError('Bad session order')
            job=(yr,part,i)
            path=file(job)
            raw,seen=packets(blob,index,part=='train')
            with np.load(target(job),allow_pickle=False) as f:rows=compress(raw,f['MAGN'])
            counts[:,0]+=seen
            counts[:,1]+=np.bincount(raw[:,4].astype(int),minlength=2)
            counts[:,2]+=np.bincount(rows['kind'],minlength=2)
            save(path,**rows)
            n+=1
        assert n==(N if part=='train' else VAL)[yr]
        summary[part]=dict(records=n,mapped_slots=len(index),wifi=counts[0].tolist(),ble=counts[1].tolist())
        print(yr,part,n,len(index),counts.tolist(),flush=True)
    assert summary['train']['mapped_slots']==summary['validation']['mapped_slots']
    return summary


def signature():
    return {n:checksum(ROOT/n) for n in ('slot_signal/PLAN.md','slot_signal/extract.py',
                 'signal_match/extract.py','signal_match/training_lock.json','route_vote/realtime.json')}


if __name__=='__main__':
    verify(HERE/'prepare_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'packets.json',dict(zip(YEARS,pool.map(one,YEARS),strict=True)))
