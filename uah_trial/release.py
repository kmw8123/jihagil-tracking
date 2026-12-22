"""UAH only. Inference can request only the initial fix and the sensor log."""
import numpy as np
from .survey import BASE
from tracking.train import xy

# IPIN 2016 paper Table 2. Never passed to the predictor.
ASSIGNMENT = {3:(3,3,65),5:(5,4,42),7:(3,4,65),8:(5,3,42)}


def names(i):
    if i not in ASSIGNMENT:
        raise ValueError('Not an independently held UAH log')
    return (BASE+'01-Logifles/02-Evaluation/evaluation_logfile_%02d.txt'%i,
            BASE+'03-Evaluation/GT/GT_evaluation_logfile_%02d.csv'%i)


def parse(line, origin):
    fields = line.decode('utf-8-sig').strip().split(',')
    if len(fields)!=5:
        raise ValueError('Unexpected CSV schema')
    row = np.asarray([float(k) for k in fields])
    if (not np.isfinite(row).all() or row[0] < 0 or row[3] not in range(4) or
            row[4]!=20 or np.linalg.norm(xy(row[None,:],origin))>400.):
        raise ValueError('Check published UAH columns')
    return row[:4]


def launch(archive, i, origin):
    _,gt = names(i)
    with archive.open(gt) as f:
        first = f.readline(240)
    if not first.endswith(b'\n') or len(first)>=240:
        raise ValueError('Invalid first row')
    return parse(first,origin)


def sensor(archive,i):
    name,_ = names(i)
    return archive.read(name)
