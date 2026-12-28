"""Pressure support diagnostics. Stop annotations never enter the pressure stream."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from io import BytesIO,StringIO
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
from map_filter.evaluate import save,stamp,require
from lift_inertial import signals
from lift_inertial.signals import prep,prior

HERE=Path(__file__).resolve().parent
URL='https://www.gtfs.jp/niya_net/data/OpenDataSubwayBarometer.zip'
DIGEST='8a388cb447e0b167c07c00dbb69db13e64bd9f29efcf679c4c914185462fd12f'
ARCHIVE=Path(os.environ.get('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'subway-pressure28'/'observed.zip'


def fetch_zip(fetch):
    if not ARCHIVE.exists() and fetch:
        with urlopen(URL,timeout=35) as stream:
            b=stream.read(4000000)
        require(sha256(b).hexdigest()==DIGEST,'Different archive')
        ARCHIVE.parent.mkdir(exist_ok=True,parents=True)
        with ARCHIVE.open('xb') as f:
            f.write(b)
    require(prep.sha(ARCHIVE)==DIGEST,'Unexpected archive')


def confirmations(sign,last):
    confirmed=np.zeros(len(sign),int)
    confirmed[1:]=sign[1:]*(sign[1:]==sign[:-1])
    fresh=confirmed.copy()
    fresh[1:]*=last[1:]>last[:-1]
    return confirmed,fresh


def evidence(raw,start,end):
    require(len(raw)==0 or np.all(np.diff(raw[:,0])>=0),'Sensor order')
    p=raw[raw[:,1]>0]
    t=np.arange(int(np.ceil(2*start)),int(np.ceil(2*end))+1)*.5
    valid=np.zeros(len(t),bool)
    sign=np.zeros(len(t),int)
    last=np.full(len(t),-np.inf)
    lo,hi=np.searchsorted(p[:,0],[t-12.,t],side='right')
    blank=np.empty((0,4))
    previous=None
    vote=0
    for k in np.flatnonzero(hi-lo>=8):
        a,b=lo[k],hi[k]
        if t[k]-p[b-1,0]>1 or p[b-1,0]-p[a,0]<=1:continue
        last[k]=p[b-1,0]
        valid[k]=True
        if (a,b)!=previous:
            previous=(a,b)
            vote=0
            sample=p[a:b]
            if 8434.5*np.log(sample[:,1].max()/sample[:,1].min())>=1.49:
                features=prep.features(blank,blank,sample)
                direction=np.sign(features[25])
                if abs(features[25])>=1.5 and direction*features[35]>=.7:
                    vote=int(direction)
        sign[k]=vote
    confirmed,fresh=confirmations(sign,last)
    return t,valid,confirmed,fresh


def seconds(s):
    h,m,t=map(float,s.split(':'))
    return 3600*h+60*m+t


def segments(labels):
    begin=0
    for i in range(1,len(labels)+1):
        if i==len(labels) or labels[i]!=labels[begin]:
            if labels[begin] is not None:yield begin,i
            begin=i


def stops(raw,labels):
    t,ok,all_votes,fresh=evidence(raw,raw[0,0],raw[-1,0])
    c=Counter(stops=0,withLate=0,lateUsable=0,earlyEvents=0,lateEvents=0,
              earlyFresh=0,lateFresh=0,anyEvent=0,anyFresh=0,lateTicks=0,earlyTicks=0,
              lateFreshTicks=0,earlyFreshTicks=0,lateEitherDirection=0)
    reliable=ok&np.r_[False,ok[:-1]]
    for a,b in segments(labels):
        start,end=raw[a,0],raw[b-1,0]
        l,r=np.searchsorted(t,[start,start+12.5])
        u=np.searchsorted(t,end,side='right')
        c.update(stops=1,withLate=int(r<u),lateUsable=int(reliable[r:u].any()),
                anyEvent=int(all_votes[l:u].any()),anyFresh=int(fresh[l:u].any()))
        for key,sl in [('early',slice(l,min(u,r))),('late',slice(r,u))]:
            signs=all_votes[sl]
            c.update({key+'Events':int(signs.any()),key+'Fresh':int(fresh[sl].any()),
                      key+'Ticks':int(np.count_nonzero(signs)),key+'FreshTicks':int(np.count_nonzero(fresh[sl]))})
        c['lateEitherDirection']+=int((all_votes[r:u]>0).any() and (all_votes[r:u]<0).any())
    return c


def japan():
    totals=Counter()
    by_line={'丸ノ内線':Counter(),'千代田線':Counter()}
    digests=set()
    units=set()
    with ZipFile(ARCHIVE) as z:
        info=[k for k in z.infolist() if k.filename.lower().endswith('.csv')
              and not Path(k.filename).name.startswith('._')]
        require(len(info)==30 and sum(k.file_size for k in info)==16301129,'Published files')
        for item in info:
            blob=z.read(item)
            digests.add(sha256(blob).digest())
            reader=csv.reader(StringIO(blob.decode('cp932')))
            head=next(reader)
            require([head[i] for i in (2,6,10,11,18)]==['時刻','気圧','停車(正解)','正解駅','路線'],'Columns')
            data=[]
            labels=[]
            lines=set()
            for r in reader:
                require(r[10] in ('停車','走行'),'Missing tag')
                units.add(r[0])
                lines.add(r[18])
                data.append((seconds(r[2]),float(r[6])))
                labels.append(r[11] if r[10]=='停車' else None)
            require(len(lines)==1,'Different lines')
            c=stops(np.asarray(data),labels)
            c.update(files=1,measurements=len(labels),stopped=sum(k is not None for k in labels))
            totals.update(c)
            by_line[next(iter(lines))].update(c)
            if totals['files']%10==0:print(totals['files'],'files',flush=True)
    require(len(units)==6 and len(digests)==30 and
            (totals['measurements'],totals['stopped'])==(68272,22638),'Archive counts')
    return dict(all=totals,marunouchi=by_line['丸ノ内線'],chiyoda=by_line['千代田線'])


def aicos():
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'AICOS hash')
    keys=signals.order('validation')
    with np.load(BytesIO(prior.original('validation')),allow_pickle=False) as z:
        y=z['y']
    require(len(keys)==len(y)==943,'Label scope')
    summary={key:Counter(events=0,usable=0,two=0,fresh=0,twoOnlyRight=0,freshOnlyRight=0,
                         twoWrong=0,freshWrong=0) for key in ('up','down','stairs','other')}
    with ZipFile(prep.ARCHIVE) as z:
        for name,label in zip(signals.selected(z,keys),y,strict=True):
            parent=name.rsplit('/',1)[0]
            acc=prep.read_sensor(z,name,4)
            g=prep.read_sensor(z,parent+'/Gyroscope.txt',4)
            p=prep.read_sensor(z,parent+'/Barometer.txt',2)
            series=[s for s in (acc,g,p) if len(s)]
            start=min(s[0,0] for s in series)
            end=max(s[-1,0] for s in series)
            t,ok,two,fresh=evidence(p,start,end)
            sign={3:1,4:-1}.get(label,0)
            key={3:'up',4:'down',1:'stairs',2:'stairs'}.get(label,'other')
            c=summary[key]
            c.update(events=1,usable=int(ok.any()))
            for mode,v in [('two',two),('fresh',fresh)]:
                c[mode]+=int(v.any())
                if sign:
                    wrong=bool((v*sign<0).any())
                    c[mode+'Wrong']+=int(wrong)
                    c[mode+'OnlyRight']+=int(v.any() and not wrong)
    return summary


def run(fetch):
    fetch_zip(fetch)
    inputs={k:stamp(HERE/k) for k in ['PRESSURE.md','pressure.py','../vertical_modes/prepare.py',
             '../lift_causal/clock.py','../lift_inertial/signals.py','../carry_pressure/experiment.py']}
    save(HERE/'pressure-lock.json',inputs)
    result=dict(japan=japan(),aicos=aicos(),fullDetector=False,measuresTravel=False,
         fieldVerified=False,newHeldout=False,lock=stamp(HERE/'pressure-lock.json'))
    require(all(stamp(HERE/k)==v for k,v in inputs.items()),'Source drift')
    save(HERE/'pressure.json',result)
    print(result['japan']['all'],result['aicos'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    run(parser.parse_args().fetch)
