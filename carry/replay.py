"""Check rolling-buffer inference against offline batches on all validation seconds."""
import numpy as np
from runtime import CarryDistance
import dataset
import motion
from evaluate import read,checksums

def replay():
    if checksums()!=read('lock.json'):raise ValueError('Frozen files changed')
    network=CarryDistance()
    delta=[]
    for _,data in dataset.records('val'):
        t=data[:,0]
        ends=np.arange(1,np.floor(t[-1])+.01,1.)
        windows,ok=motion.bins(t,data[:,1:7],ends)
        assert ok.all()
        reference=motion.predict(motion.signals(windows),network.model)
        for sec,want in zip(ends,reference):
            subset=data[(t>=sec-2)&(t<=sec)]
            actual=network.estimate(subset[:,0],subset[:,1:4],subset[:,4:7],sec)
            if actual is None:raise ValueError('Online estimate missing')
            delta.append(abs(actual-want))
    assert len(delta)==read('validation.json')['val_scores']['ensemble']['n']
    if max(delta)>1e-4:raise ValueError('Rolling-window inference mismatch')
    print('Checks',len(delta),'maximum distance difference (m)',float(max(delta)))

if __name__=='__main__':replay()
