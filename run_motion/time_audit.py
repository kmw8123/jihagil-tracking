"""Check the nominal frame clock against the matching raw IMU endpoints, not model input."""
import os,sys,io,json
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from source import Oxford,MODES,HERE
import numpy as np
def alignment(syn,raw):
    nearness=[np.linalg.norm(raw[:,4:13]-x[4:13],axis=1) for x in syn[[0,-1]]]
    near=[np.argmin(v) for v in nearness]
    dev=max(float(v[j]) for v,j in zip(nearness,near))
    measured=raw[near[-1],0]-raw[near[0],0]
    return dict(max_deviation=dev,nominal_duration=len(syn)/100,elapsed_difference=abs(measured-len(syn)/100),
        unique=int(all((v<=v.min()+1e-9).sum()==1 for v in nearness)))

def main():
    archive=Oxford()
    report={}
    for mode in MODES:
        stats=[]
        for imu,_ in archive.pairs(mode):
            raw=np.loadtxt(io.BytesIO(archive.read(imu.replace('/syn/','/raw/'))),delimiter=',')
            syn=np.loadtxt(io.BytesIO(archive.read(imu)),delimiter=',')
            stats.append(alignment(syn,raw))
        report[mode]={('max_'+k).replace('max_max','max'):float(max(x[k] for x in stats)) for k in ['elapsed_difference','max_deviation']}
        report[mode].update(sessions=len(stats),unique=sum(x['unique'] for x in stats))
        print(mode,report[mode],flush=True)
    (HERE/'time_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')

if __name__=='__main__':main()
