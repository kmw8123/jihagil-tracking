"""Encode receiver histories and inertial shapes at independent times."""
import numpy as np
from scipy.ndimage import maximum_filter1d

PACKET=('time','age','db','kind','source')
TOP=12
LAGS=np.array([0,10,20])
DIST=np.arange(0,18.1,1.5)


def channels(ref):
    if not ref:
        raise ValueError('No reference walks')
    n=max(int(a['source'].max(initial=-1)) for a in ref)+1
    support=np.zeros(n,int)
    score=np.zeros(n)
    types=np.zeros(n,int)
    for a in ref:
        power=np.zeros(n)
        np.maximum.at(power,a['source'],np.maximum(0,a['db']+103)*(a['age']<=5))
        support+=power>0
        score+=power**2
        types[a['source']]=a['kind']
    out=[]
    for k,limit in enumerate((192,80)):
        j=np.flatnonzero((support>=2)&(types==k))
        order=np.argsort(-score[j],kind='stable')
        out.append(j[order[:limit]])
    return out


def streams(w,mode,keys):
    if mode not in ('full','none','sparse'):
        raise ValueError('Unsupported receiver mask')
    if mode=='sparse':
        if np.any(w['kind'][w['selected']]!=0):
            raise ValueError('Unexpected BLE')
        choose=w['selected']
    elif mode=='none':
        choose=np.zeros(len(w['time']),bool)
    else:
        choose=np.ones(len(w['time']),bool)
    t=w['t']
    if not len(t) or not np.isfinite(t).all() or not np.allclose(np.diff(t),.5,atol=1.e-6):
        raise ValueError('Irregular ticks')
    results=[]
    for k,ids in enumerate(keys):
        a=np.zeros((len(t),max(len(ids),1)),dtype='f4')
        mask=choose&(w['kind']==k)&(w['db']>-104)&(w['age']<=5.)
        if len(ids) and mask.any():
            src=w['source'][mask]
            when=w['time'][mask]
            row=t.searchsorted(when)
            order=ids.argsort()
            ix=order[ids[order].searchsorted(src).clip(max=len(order)-1)]
            use=(ids[ix]==src)&(row<len(t))&(when>t[0]-.5)
            strength=(104.+w['db'][mask])*np.exp(-w['age'][mask]/12.)
            np.maximum.at(a,(row[use],ix[use]),strength[use])
        # Even span, origin 4 gives offsets -9 through 0. Keep past-only windows.
        results.append(maximum_filter1d(a,10,axis=0,origin=4,mode='constant'))
    return results


def unit(x):
    return x/np.maximum(1.e-6,np.linalg.norm(x,axis=-1,keepdims=True))


def shape(w,v,f,ticks):
    n=len(v)
    if (f.shape!=(n,) or len(w['mag'])!=n or not np.isfinite(v).all()
            or np.any(ticks<0) or np.any(ticks>=n)):
        raise ValueError('Invalid sensor inputs')
    # Never search for a future fix. At a stop, the current tick remains current.
    start=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],np.arange(n),0))
    trail=np.cumsum(v)
    arc=np.cumsum(abs(v))
    i=ticks[:,None]
    j=np.searchsorted(arc,arc[i]-DIST,side='left')
    j=np.minimum(i,j)
    j[:,0]=ticks
    use=(j>=start[i])&(i-j<=80)&((arc[i]-arc[j])>=DIST-.95)
    mag=use&w['valid'][j]
    m=np.where(mag[:,:,None],w['mag'][j],0.)
    avg=m.sum(1)/mag.sum(1,keepdims=True).clip(1)
    field=np.tanh((m-[45.,-10.,30.])/[22.,32.,20.])*2.
    absolute=(np.concatenate((np.cos(field),np.sin(field)),2)*mag[:,:,None]).reshape(len(ticks),-1)
    diff=(np.tanh((m-avg[:,None])/9.)*mag[:,:,None]).reshape(len(ticks),-1)
    d=(trail[i]-trail[j])*use
    turn=np.diff(d,axis=1)*(use[:,1:]&use[:,:-1])
    turn=turn/np.maximum(.8,abs(turn))
    return dict(direction=unit(np.c_[turn.real,turn.imag]),ab=unit(absolute),
        variation=unit(diff),mag=m,seen=mag,disp=d,use=use)


def encode(w,v,f,ticks,keys,mode):
    x=shape(w,v,f,ticks)
    wifi,ble=streams(w,mode,keys)
    lag=ticks[:,None]-LAGS
    for tag,a in (('wifi',wifi),('ble',ble)):
        data=a[lag.clip(0)]*(lag>=0)[:,:,None]
        x[tag]=data
        # Relative strength highlights strong APs; keep the raw vectors for pair agreement.
        x[tag+'_unit']=unit(np.maximum(data-5,0.)**1.4)
    return {k:(a.astype('f4') if a.dtype.kind=='f' else a) for k,a in x.items()}|dict(floor=f[ticks])


def pick(d,i):
    return {k:v[i] for k,v in d.items()}


def join(rows):
    return {k:np.concatenate([r[k] for r in rows],axis=0) for k in rows[0]}


def marker(w,keys):
    y=w['mark'][1:]
    idx=w['t'].searchsorted(y[:,0],side='right')-1
    ok=(idx>=0)&(y[:,0]-w['t'][idx]<=.501)
    idx=idx[ok]
    row=encode(w,w['v'],w['f'],idx,keys,'full')
    return row|dict(z=w['z'][1:][ok],floor=y[:,3][ok])


def rank(x,b):
    # Dot products are for shortlisting only. No prior position is used.
    value=np.zeros((len(x['floor']),len(b['floor'])),dtype='f4')
    for k,weight in [('ab',1.2),('variation',.95),('direction',.9)]:
        value+=weight*(x[k]@b[k].T)
    for key,scale in [('wifi_unit',3.),('ble_unit',1.25)]:
        for j,w in enumerate((1.,.66,.38)):
            value+=scale*w*(x[key][:,j]@b[key][:,j].T)
    return np.round(value,4)


def shortlist(x,b):
    # Each measured position acquires at most one slot, even if the survey repeats.
    ix=np.zeros((len(x['floor']),TOP),int)
    score=np.zeros(ix.shape,dtype='f4')
    allowed=np.zeros(ix.shape,bool)
    for f in np.unique(x['floor'][np.isfinite(x['floor'])]):
        bank=np.flatnonzero(b['floor']==f)
        if not len(bank):
            continue
        bank=bank[np.argsort(b['z'][bank],kind='stable')]
        _,starts=np.unique(b['z'][bank],return_index=True)
        count=min(len(starts),TOP)
        group=np.cumsum(np.isin(np.arange(len(bank)),starts))-1
        row=pick(b,bank)
        ids=np.flatnonzero(x['floor']==f)
        for j in range(0,len(ids),160):
            t=ids[j:j+160]
            v=rank(pick(x,t),row)
            maximum=np.maximum.reduceat(v,starts,axis=1)
            best=np.minimum.reduceat(np.where(v==maximum[:,group],np.arange(len(bank)),len(bank)),starts,axis=1)
            nearest=np.argsort(-maximum,axis=1,kind='stable')[:,:count]
            ix[t,:count]=bank[np.take_along_axis(best,nearest,1)]
            score[t,:count]=np.take_along_axis(maximum,nearest,1)
            allowed[t,:count]=True
    return ix,score,allowed
