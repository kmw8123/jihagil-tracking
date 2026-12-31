import numpy as np
from .data import WIDTH

EPOCHS = (3,6,10,15,22,30)
CHANNELS = WIDTH + 61
GYRO = np.r_[np.arange(4,WIDTH,6),np.arange(5,WIDTH,6),CHANNELS-3:CHANNELS]
PRESS = np.arange(CHANNELS-6,CHANNELS-3)

def normalize(x,mean,std):
    z = np.clip((x-mean)/std,-5.,5.).astype('f')
    z[np.ix_(x[:,-1]==0,GYRO)] = 0.
    z[np.ix_(x[:,-4]==0,PRESS)] = 0.
    return z
