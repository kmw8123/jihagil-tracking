"""Synthetic and split-isolation regression checks. No private sources needed."""
import numpy as np
from .data import members
from .model import Fingerprint,aged_scans
from .optional import on_filter_clock
from .prepare import reduce_records


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")


def radio(key,t,db):
    return f"WIFI;{t};;secret_name;fake_{key};;{db}\n".encode()


def check():
    class Dummy:
        def namelist(self):
            return [f"2020_IPIN_Competition_Track03/01-Logfiles/01-Training/{i}.txt"
                    for i in range(78)]+["other/01-Training/unrelated.txt"]
    assert len(members(Dummy(),"2020","train"))==78
    reject(lambda:members(Dummy(),"2020","other"))
    keys={}
    message=radio("old",.1,-38)+b"POSI;2;0;private\n"
    cleaned=reduce_records(message,keys)
    assert b"fake" not in cleaned and b"private" not in cleaned and b"secret" not in cleaned
    t=.5*np.arange(1,31)
    speed=np.ones(len(t))
    examples=[]
    for i in range(15):
        training=radio(i,.1,-40)+radio(i,.6,-48)
        refs=np.array([[i*8,2,1],[i*8,2,1]],dtype=float)
        examples.append((training,t[:2],speed[:2],refs))
    model=Fingerprint(examples)
    data=radio(2,.2,-42)+radio(3,2.3,-41)
    prefix=model.localize(data,t[:4],speed[:4])
    whole=model.localize(data+radio(1,2.1,-20),t,speed)
    np.testing.assert_allclose(prefix,whole[:4],equal_nan=True,atol=1e-5)
    assert whole[0,0]==16 and whole[-1,3]==0 and np.isnan(whole[-1,:3]).all()
    assert model.localize(radio("unknown",.1,-36),t,speed)[:,3].sum()==0
    reject(lambda:model.localize(data,t+.01,speed))
    aligned=on_filter_clock(whole,[.499,.5,.501,1.,2.,99.])
    assert aligned[0,3]==aligned[-1,3]==0
    np.testing.assert_array_equal(aligned[1:5],whole[[0,0,1,3]])
    short=data.splitlines()[0]
    old=aged_scans(short,[3.0],speed)[1][0]
    slow=aged_scans(short,[3.0],speed*0)[1][0]
    assert old[b"fake_2"]<slow[b"fake_2"]
    print("Prefix, sparse reception, age, unknown IDs, fixed-clock and split checks passed")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    check()
