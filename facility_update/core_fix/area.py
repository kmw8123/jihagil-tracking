"""Evaluate a soft area correction against the frozen 2019 validation tracks."""
from hashlib import sha256
from collections import Counter
import numpy as np
from ..motion_fix import validate as fit
from ..motion_fix.development import changes
from .geometry import layout,motifs,v
from .zone import correct
from .raster import HERE,p,stats,score

def run():
    config,tree,slope=fit.net()
    prior=fit.read('validation')
    p.check(prior['selected']=='learned_20','Frozen validation')
    source={name:p.sha(HERE/name) for name in ['PLAN.md','area.py','geometry.py','zone.py',
         '../ink/treads.py','../branches/validate.py','../motion_fix/fusion.py','../motion_fix/validation.json']}
    ctr=v.controls()
    shapes=motifs()
    storage=[];seal=sha256()
    for s,f in p.src.files(p.src.VAL):
        w=p.src.view(s,f);t=w['t']
        marks,_,_=layout(w['start'],ctr,shapes)
        raw=fit.model.predict(w,*config)
        message=fit.packet(tree,fit.gps(f),t,w['start'],raw)
        tracks={}
        for label in ('off',prior['selected']):
            before,_,events=fit.combine(t,raw,w['start'],(0,1,2),slope,message,label)
            after,used=correct(before,w['p'],marks,events,slope,w['start'])
            np.testing.assert_array_equal(before[:,2],after[:,2])
            for n in (len(t)//4,len(t)//2,3*len(t)//4):
                part,_=correct(before[:n],w['p'][:n+1],marks,events[:n],slope,w['start'])
                np.testing.assert_array_equal(after[:n],part)
            tracks[label]=before,after,used
            seal.update(before.tobytes());seal.update(after.tobytes())
        storage.append((t,f,tracks))
    p.src.save_json(HERE/'area_seal.json',dict(prediction=seal.hexdigest(),source=source,prefixes=6*len(storage)))
    labels=[(t,p.src.label(f),r) for t,f,r in storage]
    table={}
    for k in ('off',prior['selected']):
        a,b=[[score(t,r[k][i],y) for t,y,r in labels] for i in (0,1)]
        for key,val in stats(a).items():p.check(prior['table'][k][key]==val,key)
        totals=sum([Counter(r[k][2]) for _,_,r in labels],Counter())
        table[k]=dict(control=stats(a),current=stats(b),observed=dict(totals),
             changes=changes(a,b),touched=sum(bool(r[k][2]['corrected']) for _,_,r in labels))
    p.src.save_json(HERE/'area.json',dict(validation=True,field_verified=False,
          signature=p.sha(HERE/'area_seal.json'),scores=table))
    for k,r in table.items():print(k,r['current'],r['observed'],r['changes'])
if __name__=='__main__':run()
