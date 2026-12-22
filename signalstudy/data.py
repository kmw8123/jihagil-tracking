"""Restricted training/validation input adapter. Never touches the separate evaluation set."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import re

from tracking.motion import encode, predict
from tracking.train import xy

ROOT=Path(__file__).resolve().parents[1]
PREFIX={
    "2020":("01-Logfiles/01-Training/","01-Logfiles/02-Validation/"),
    "2022":("01 Logfiles/01 IPIN2022_T3_TrainingData (training)/",
            "01 Logfiles/02 IPIN2022_T3_TestingTrials (validation)/"),
    "2025":("01 Logfiles/01 - Training/","01 Logfiles/02 - Testing/"),
}
SIZES={"2020":(78,13),"2022":(89,24),"2025":(72,2)}


def members(z,year,part):
    slot=("train","validation").index(part)
    prefix=year+"_IPIN_Competition_Track03/"+PREFIX[year][slot]
    allowed=sorted(n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(".txt"))
    if len(allowed)!=SIZES[year][slot] or len(set(allowed))!=len(allowed):
        raise ValueError("Unexpected permitted partition size")
    return allowed


class Inputs:
    def __init__(self,root,year,archive=None):
        root=Path(root).resolve(strict=True)
        if root.is_relative_to(ROOT):
            raise ValueError("Require an external private cache")
        self.archive=Path(archive) if archive else root/f"{year}_IPIN_Competition_Track03.zip"
        self.year=year
        self.site=root/year
        self.private=(self.site/"signalstudy").resolve()
        if not self.private.is_relative_to(self.site.resolve()) or self.private.is_relative_to(ROOT):
            raise ValueError("Unsafe output folder")
        self.private.mkdir(exist_ok=True,mode=0o700)
        with np.load(self.site/"train/train-000.npz",allow_pickle=False) as a:
            self.origin=a["POSI"][0,1:3]
        with np.load(ROOT/"models"/("ipin"+year)/"speed.npz",allow_pickle=False) as a:
            self.model=dict(a)

    def records(self,part):
        # The training reference times select offline exemplars. The validation
        # grid is computed from sensor callbacks alone with a fixed zero origin.
        with ZipFile(self.archive) as z:
            for i,name in enumerate(members(z,self.year,part)):
                file=self.site/part/(part+f"-{i:03}.npz")
                with np.load(file,allow_pickle=False) as a:
                    sensors={key:a[key] for key in ("ACCE","GYRO","PRES","GNSS")}
                    refs=a["POSI"] if part=="train" else None
                payload=z.read(name)
                first=re.search(rb"(?m)^ACCE;([0-9]+[.]?[0-9]*);",payload)
                if (first is None or abs(float(first[1])
                                   -sensors["ACCE"][0,0])>.001):
                    raise ValueError("Archive and cached sensor order mismatch")
                # RF payload no longer contains labels or any non-radio records.
                radio=b"\n".join(re.findall(rb"(?m)^(?:WIFI|BLE4);[^\r\n]+",payload))
                del payload
                encoded=encode(sensors,0.)
                speed=predict(encoded,self.model)
                del sensors
                if refs is None:
                    times=encoded["t"]
                    candidates=None
                else:
                    times=refs[:,0]
                    candidates=np.c_[xy(refs,self.origin),refs[:,3]]
                if np.any(np.diff(times)<0):
                    raise ValueError("Nonmonotone observation grid")
                yield i,radio,times,speed,candidates

    def labels_for_scoring(self,i):
        with np.load(self.site/"validation"/f"validation-{i:03}.npz",allow_pickle=False) as a:
            return a["POSI"]
