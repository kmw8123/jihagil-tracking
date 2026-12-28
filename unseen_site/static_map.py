"""Cold map mode. Official surveyed geometry only. Radio keys remain transient."""
import io, zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from .source import RAW,PACKAGE,raw17,check
from tracking.train import xy

CELL=.12
def load_map(site,start):
    with zipfile.ZipFile(RAW/'heldout_sources'/(PACKAGE+'.zip')) as z:
        def raw(name):
            return z.read(PACKAGE+'/02-Supplementary_Materials/'+name)
        text=raw('Maps/calib_mapa_'+site+'.cal').decode('latin1')
        rows=[x.split() for x in text.splitlines() if x.strip() and not x.startswith('%')]
        levels={};cal={}
        for file,fl,_,lat,lon,rot,scale in zip(*rows,strict=True):
            lat,lon,rot,scale=map(float,(lat,lon,rot,scale))
            with Image.open(io.BytesIO(raw('Maps/'+file))) as img:
                w,h=[round(k*scale/CELL) for k in img.size]
                pic=np.asarray(img.convert('L').resize((w,h),Image.Resampling.BOX))
            # A wall penalty is a prior. Text, doors and stairs also generate ink.
            near=distance_transform_edt(pic>203)*CELL
            levels[int(fl)]=np.clip(near,0,1.5)
            origin=complex(*xy(np.array([[0,lat,lon]]),start[1:3])[0])
            c=(origin,np.exp(1j*np.radians(rot)),w,h)
            cal[int(fl)]=c
        fixed={}
        radio={'CAR':'Positions_BLE_CAR.txt','UJIUB':'Positions_WIFI_UJIUB.txt'}
        if site in radio:
            for line in raw(radio[site]).decode('latin1').splitlines()[1:]:
                a=line.split()
                if len(a)<5:continue
                key=a[0].split(';')[-1].lower()
                ll=np.array([[0,float(a[1]),float(a[2])]])
                fixed[key]=(complex(*xy(ll,start[1:3])[0]),int(a[-2]))
    return levels,cal,fixed

def observations(f,fixed):
    if not fixed:return []
    events=[]
    for line in raw17(f).splitlines():
        if not line.startswith((b'BLE4;',b'WIFI;')):continue
        v=line.rstrip(b';\r').decode('latin1').split(';')
        try:
            key=(v[2]+':'+v[3] if v[0]=='BLE4' else v[4]).lower()
            ts,rss=float(v[1]),float(v[-1])
            if key in fixed and np.isfinite(ts) and -110<=rss<-5:
                events.append((ts,*fixed[key],rss))
        except (IndexError,ValueError):pass
    return sorted(events,key=lambda a:a[0])

def observe(events,times):
    # Only newly arrived signals trigger a reset or a likelihood update.
    out=[];i=0;last={}
    for t in times:
        changed=False
        while i<len(events) and events[i][0]<=t:
            ts,loc,fl,db=events[i];i+=1
            if t-ts<=3:
                last[(loc,fl)]=(ts,db)
                changed=True
        if not changed:out.append(None);continue
        recent=[(db-3*(t-ts),loc,fl) for (loc,fl),(ts,db) in last.items() if t-ts<=2.5]
        recent.sort(key=lambda a:a[0],reverse=True)
        db,loc,fl=recent[0]
        if db< -91:out.append(None);continue
        top=[(10**((v-db)/12),p) for v,p,g in recent[:4] if g==fl]
        center=sum(w*p for w,p in top)/sum(w for w,_ in top)
        width=float(np.clip(2.8+(-db-57)*.16,2.8,9))
        out.append((center,fl,width))
    return out

def wall(d,z,fl):
    layers,refs,_=d
    # Clamp layer lookup only. The output level stays the barometer estimate.
    key=min(layers,key=lambda k:abs(k-fl))
    layer=layers[key]
    origin,rot,w,h=refs[key]
    pix=(z-origin)*rot/CELL
    col=np.floor(.5*w+pix.real).astype(int);row=np.floor(.5*h-pix.imag).astype(int)
    inside=(col>=0)&(col<w)&(row>=0)&(row<h)
    vals=layer[np.clip(row,0,h-1),np.clip(col,0,w-1)]
    return np.where(inside,vals,-.6)

def locate(w,raw,d,obs,seed=9147,n=768):
    """Bootstrap filter. No marker coordinates other than the start, no future observations."""
    rng=np.random.default_rng(seed)
    ph=w['phase'];gyro=bool(w['hasgyro'])
    turns=w['turn'];start=w['start']
    pos=.24*(rng.normal(size=n)+1j*rng.normal(size=n))
    offset=rng.normal(0,.55,n)
    stride=rng.normal(1,.13,n)
    wt=np.full(n,1/n)
    result=np.full_like(raw,np.nan)
    prev=0j;last=0j;last_az=None;az=None
    level=start[3]
    for i,row in enumerate(raw):
        if not np.isfinite(row).all():continue
        fl=row[2]
        if fl in d[0]:level=fl
        rot=d[1][min(d[1],key=lambda k:abs(k-level))][1]
        z=complex(*row[:2]);speed=min(1.5,abs(z-prev));prev=z
        if abs(ph[i])>.05:
            az=np.angle(ph[i])+w['phi'][i]-.5*turns[i]
        if az is None:continue
        if last_az is None:last_az=az
        turn=.5*(turns[i]+(turns[i-1] if i else 0))
        if gyro:
            offset+=turn+last_az-az
            offset=np.angle(np.exp(1j*offset))*.978+rng.normal(0,.054,n)
        else:
            offset=.91*offset+rng.normal(0,.12,n)
        last_az=az
        stride=np.clip(.99*stride+.01+rng.normal(0,.014,n),.55,1.45)
        ang=az+offset
        # A weak, reversible corridor-axis prior in the plan coordinate frame.
        error=np.angle(np.exp(8j*(ang+np.angle(rot))))/8
        ang=ang-.52*error
        step=speed*stride*np.exp(1j*ang)
        proposed=pos+step
        if speed>.03:
            clearance=np.minimum(wall(d,pos+.5*step,level),wall(d,proposed,level))
            bad=np.maximum(0,.36-clearance)
            wt*=np.exp(-6*bad-.025*(offset/.55)**2)
        pos=proposed
        obs_i=obs[i]
        if obs_i is not None:
            centre,floor,sigma=obs_i
            if level==floor:
                # New global hypotheses can re-enter after an accumulated drift.
                m=n//20
                ids=rng.choice(n,m,replace=False)
                pos[ids]=centre+sigma*.6*(rng.normal(size=m)+1j*rng.normal(size=m))
                wt[ids]=.12*wt.sum()/m
                gap=abs(pos-centre)/sigma
                wt*=np.exp(-.32*np.minimum(gap,6)**2)
        wt/=wt.sum()
        best=pos[np.argmax(wt)]
        center=wt@pos
        if np.abs(center-best)>4:
            # Approximate local posterior mass at a fixed number of quantiles.
            anchors=pos[np.searchsorted(wt.cumsum(),(np.arange(12)+.5)/12)]
            dist=abs(anchors[:,None]-pos)
            local=np.exp(-.5*(dist/2.5)**2)*wt
            roww=local[np.argmax(local.sum(1))]
            center=roww@pos/roww.sum()
        dif=center-last
        last+=dif*min(1.,1.5/max(abs(dif),1.e-10))
        result[i]=(last.real,last.imag,level)
        if wt@wt>2./n:
            ids=np.searchsorted(wt.cumsum(),(np.arange(n)+rng.random())/n)
            pos=pos[ids]+.045*(rng.normal(size=n)+1j*rng.normal(size=n))
            offset=offset[ids];stride=stride[ids];wt.fill(1./n)
    return result
