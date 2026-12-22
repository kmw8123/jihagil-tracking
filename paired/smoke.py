"""Three real route clouds with synthetic phone readings. Tests the wiring only."""
from checks.test_tracking import synthetic
import numpy as np
from joint_eval.tables import normalized
from joint_eval.metrics import evaluate
from stationmap import load_station
from .station import replay,forest,load_links
from tracking.train import xy
import sys

def main(app):
    clf=forest()
    raw=synthetic(12)
    s=raw['GYRO'][:,0]
    raw['AHRS']=np.c_[s,s*0,s*0,s*0]
    for name in ['gangnam','ddp','wangsimni']:
        station=load_station(app,name)
        start=station.reference("exit-1")
        x,y=xy(start[None],station.geo["origin"])[0]
        t=10_100_000_000
        marks=[dict(trip='A',t_ns=ns,x_m=float(x),y_m=float(y),floor=int(start[3])) for ns in [0,t]]
        events=[dict(trip='A',start_ns=0,end_ns=t,facility='flat',direction='level')]
        for source in [raw,{k:v for k,v in raw.items() if k!='AHRS'},dict(raw,PRES=np.empty((0,2)))]:
            rows=list(normalized(replay(source,station.geo,load_links(app,name),start,clf,"A",75),"predictions"))
            assert len(rows)==23
            assert all(r['available_ns']==r['t_ns']+75_000_000 for r in rows)
            assert evaluate(marks,events,rows)
            print(name,"pressure" if len(source['PRES']) else "no pressure","v2" if "AHRS" in source else "v1",len(rows),'schema OK')
if __name__=='__main__':main(sys.argv[1])
