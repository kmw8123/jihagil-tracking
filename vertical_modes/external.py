"""Cross-source stress check. No pressure, and no fit on this staircase source."""
from .experiment import FREEZE,MODEL,hashes,predict,stats
from .prepare import CACHE,features,write,np,json
from activity.experiment import ZFILE, ZIP_SHA, read_trial, digest
import zipfile
import joblib


def external():
    if hashes()!=json.loads(FREEZE.read_text())["hashes"] or digest(ZFILE)!=ZIP_SHA:
        raise ValueError("Frozen input mismatch")
    model=joblib.load(MODEL)
    preferred=("pants_pocket","hand","upper_pocket")
    candidates={}
    with zipfile.ZipFile(ZFILE) as z:
        for n in z.namelist():
            p=n.split("/")
            if len(p)!=5 or p[2] not in preferred or p[3] not in ("upstairs","downstairs"):
                continue
            if n.endswith(".csv"):
                candidates.setdefault((p[1],p[3]),[]).append((preferred.index(p[2]),n))
        x=[]; y=[]
        for (_,mode),seq in sorted(candidates.items()):
            a=read_trial(z.read(min(seq)[1]),mode)
            a[:,0]/=1000.
            x.append(features(a[:,:4],a[:,[0,4,5,6]],np.empty((0,2))))
            y.append(1 if mode=="upstairs" else 2)
    report={"people":len(set(k[0] for k in candidates)),"raw_files":sum(map(len,candidates.values())),
            "kept_up":y.count(1),"kept_down":y.count(2),
            "results":stats(y,predict(model,np.array(x)))}
    write(CACHE/"supplemental.json",report)
    print(report)


if __name__=="__main__":
    external()
