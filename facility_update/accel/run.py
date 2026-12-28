"""Mask both pressure and gyro. Label access after all nine prediction digests."""
import json
import numpy as np
from .motion import HERE,src,train,hashes,forecast,detect,digest,score,total

def run():
    lock=json.loads((HERE/'fit.json').read_text('utf8'))
    src.check(lock['source']==hashes(*lock['source']) and lock['train']==src.TRAIN and lock['val']==src.VAL,'Inputs')
    model,checks=train()
    src.check(all(lock[k]==v for k,v in checks.items()),'Model change')
    variants={'hold':'hold','challenger':lock['challenger']}
    forecasts=[]
    signs=[]
    for s,f in src.files(src.EVAL):
        r=forecast(model,s,f,True)
        output={name:detect(*r[1:],cfg) for name,cfg in variants.items()}
        for n in (3,len(r[0])//2,len(r[0])-1):
            for name,cfg in variants.items():
                np.testing.assert_array_equal(output[name][:n],detect(r[1][:n],r[2][:n],cfg))
        forecasts.append((s,f,r,output))
        signs.append(digest(*r,*output.values()))
    manifest=dict(source=hashes('fit.json','run.py'),walks=len(signs),eval=src.EVAL,
                  bundle=digest(np.array(signs,dtype='S64')),variants=variants)
    src.save_json(HERE/'sealed.json',manifest)
    groups={}
    for s,f,r,output in forecasts:
        y=src.label(f)
        with np.load(f,allow_pickle=False) as original:
            missing=not len(original['PRES'])
            empty=not len(original['GYRO'])
        for group in ['all',s,('no_pressure' if missing else 'pressure')]+(['neither_sensor'] if missing and empty else []):
            groupRows=groups.setdefault(group,{})
            for name,e in output.items():
                groupRows.setdefault(name,[]).append(score(r,e,y))
    sums={k:{name:dict(walks=len(t),**total(t)) for name,t in rows.items()} for k,rows in groups.items()}
    report=dict(field_verified=False,development=True,selected=lock['selected'],source=hashes('sealed.json'),
                scores=sums)
    src.save_json(HERE/'scores.json',report)
    print(sums['all'],sums.get('neither_sensor'))
if __name__=='__main__':run()
