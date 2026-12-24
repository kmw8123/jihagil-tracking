"""Pure vector diagnostics at measured instants. No labels in open-loop tracks."""
import numpy as np


def check(ok,text):
    if not ok:
        raise ValueError(text)


def trajectory(v):
    check(v.ndim==1 and len(v)>0 and np.isfinite(v).all(),'Invalid vectors')
    return np.cumsum(v,dtype=complex)


def compare(est,true):
    diff=abs(est-true)
    ok=(abs(est)>=1)&(abs(true)>=1)
    angle=abs(np.angle(est[ok]*true[ok].conjugate(),deg=True))
    mean=lambda x:round(float(np.mean(x)),4) if len(x) else None
    q=lambda x,p:round(float(np.quantile(x,p)),4) if len(x) else None
    length=abs(est)-abs(true)
    return dict(n=len(diff),pass3=int((diff<=3.).sum()),pass5=int((diff<=5.).sum()),
        beyond15=int((diff>15.).sum()),mean_m=mean(diff),median_m=q(diff,.5),p90_m=q(diff,.9),
        mean_true_m=mean(abs(true)),mean_est_m=mean(abs(est)),length_mae_m=mean(abs(length)),
        length_bias_m=mean(length),angle_n=len(angle),angle_mae_deg=mean(angle),
        angle_median_deg=q(angle,.5),angle_over45=int((angle>45).sum()))


def grade(t,base,common,actual,paths,y,point,origin,filtered=None):
    check(len(t)>0 and np.isfinite(t).all() and np.all(abs(np.diff(t)-.5)<1e-6),
          'Display clock')
    n=len(y)-1
    k=t.searchsorted(y[:,0],side='right')-1
    check(n>0 and k[0]==-1 and point.shape==(n+1,) and abs(point[0]-origin)<1.e-5 and
          np.all(np.diff(k)>0) and np.all(y[1:,0]-t[k[1:]]<=.501),'Marker alignment')
    j=k[1:]
    segment=np.diff(point)
    turn=np.full(n,-1.)
    angle=abs(np.angle(segment[1:]*segment[:-1].conjugate(),deg=True))
    turn[1:]=np.where((abs(segment[1:])>=4.)&(abs(segment[:-1])>=4.),angle,-1.)
    data=dict(segment=segment,cumulative=point[1:]-origin,dt=np.diff(y[:,0]),
              time=y[1:,0]-y[0,0],change=np.diff(y[:,3])!=0,turn=turn)
    for key,screen in [('baseline',base),('common',common),('actual',actual),
                       ('filtered',base if filtered is None else filtered)]:
        v=screen[j]
        data[key+'_error']=abs(v[:,0]+1j*v[:,1]-point[1:])
        data[key+'_level']=v[:,2]==y[1:,3]
    for key,path in paths.items():
        data[key+'_cumulative']=path[j]
        data[key+'_segment']=np.diff(np.r_[0j,path[j]])
    return data


def screen(x,key):
    d=x[key+'_error']
    same=x[key+'_level']
    finite=np.isfinite(d)
    return dict(n=len(d),xy3=int((d<=3.).sum()),xy5=int((d<=5.).sum()),
                joint3=int(((d<=3.)&same).sum()),joint5=int(((d<=5.)&same).sum()),
                floor=int(same.sum()),missing=int((~finite).sum()),
                p50_m=round(float(np.median(d[finite])),4) if finite.any() else None)


def group(items,detail):
    x={k:np.concatenate([w[k] for w in items]) for k in items[0]}
    result=dict(walks=len(items),marks=len(x['dt']))
    for key in ('baseline','common','actual','filtered'):
        result[key]=screen(x,key)
    for kind in ('raw','active'):
        result[kind]={k:compare(x[kind+'_'+k],x[k]) for k in ('segment','cumulative')}
    if not detail:
        return result
    def table(key,groups):
        target=x[key]
        check(np.all(np.sum(list(groups.values()),axis=0)==1),'Group masks')
        return {k:compare(x['active_'+key][take],target[take]) for k,take in groups.items()}
    d=abs(x['segment'])
    a=x['turn']
    t=x['dt']
    u=x['time']
    result.update(
        distance=table('segment',dict(to5=d<=5,to15=(d>5)&(d<=15),to30=(d>15)&(d<=30),far=d>30)),
        angle=table('segment',dict(unknown=a<0,small=(a>=0)&(a<=30),middle=(a>30)&(a<=90),large=a>90)),
        interval=table('segment',dict(to12=t<=12,to30=(t>12)&(t<=30),long=t>30)),
        elevation=table('segment',dict(change=x['change'],same=~x['change'])),
        since_start=table('cumulative',dict(to30=u<=30,to90=(u>30)&(u<=90),
                                 to180=(u>90)&(u<=180),long=u>180)))
    result['by_distance_turn']={}
    for k,mask in dict(to5=d<=5,to15=(d>5)&(d<=15),to30=(d>15)&(d<=30),far=d>30).items():
        result['by_distance_turn'][k]={}
        for h,take in dict(unknown=a<0,small=(a>=0)&(a<=30),middle=(a>30)&(a<=90),large=a>90).items():
            result['by_distance_turn'][k][h]=compare(x['active_segment'][mask&take],x['segment'][mask&take])
    return result
