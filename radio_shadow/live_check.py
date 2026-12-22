"""Match every causal mobile correction and weight against frozen vectorized predictions."""
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_visits.replay import OUT,sha,rec,base,baseline,measure,tables,evaluate
from . import phone,streams as st,mobile
from .live import LiveBlend


def source():
    return mobile.source()|st.code('live.py','live_check.py','mobile.json')


def live(gps,off,v,r):
    c=LiveBlend()
    display=off.copy()
    weights=np.zeros(len(v))
    g,o=phone.xy(gps),phone.xy(off)
    for i in range(len(v)):
        # Only this tick's ranked visits are available at step i.
        values=np.where(r['valid'][i],r['multi'][i],0.)
        j=int(np.argmax(values))
        p=None if values[j]==0. else (complex(r['z'][i,j]),float(values[j]))
        pos=c.update(complex(g[i]),complex(o[i]),float(off[i,2]),complex(v[i]),p)
        display[i,:2]=pos.real,pos.imag
        weights[i]=c.weight
        if len(c.evidence)>11:
            raise ValueError('History exceeded 5 seconds')
    return display,weights


def main():
    sig=source()
    baseline_files=base.read_cache()
    magnetic=st.jsonfile(OUT/'outputs.json')
    if magnetic['source']!=mobile.stability.signature()['prior']:
        raise ValueError('Visit model mismatch')
    ticks=walks=0
    maximum=peak=0.
    scores=[]
    for year,count in rec.N.items():
        for i in range(count):
            path=OUT/f'{year}-{i}.npz'
            f=rec.file(year,i)
            if sha(path)!=magnetic['files'][path.name] or sha(f)!=baseline_files['files'][f.name]:
                raise ValueError('Changed cache')
            with np.load(path,allow_pickle=False) as a:
                r={k:a[k] for k in ('z','multi','valid','radio')}
            with np.load(f,allow_pickle=False) as a:
                g,o,t=a['both'],a['rotation'],a['t']
            with np.load(baseline.path((year,'validation',i)),allow_pickle=False) as a:
                v=a['v']
            screen,w=live(g,o,v,r)
            all_views,weights=phone.choose(g,o,v,r)
            diff=abs(phone.xy(screen)-phone.xy(all_views['conservative_turn']))
            maximum=max(maximum,float(diff.max()))
            peak=max(peak,float(abs(w-weights['conservative']).max()))
            if maximum>1.e-6 or peak>1.e-7:
                raise ValueError(('Online mismatch',year,i,int(diff.argmax()),maximum,peak))
            with np.load(rec.source(year,i),allow_pickle=False) as a:
                y=a['POSI']
            scores.append(evaluate(t,screen,y,rec.geo(year)[0]['origin']))
            ticks+=len(t)
            walks+=1
    actual=tables(np.vstack(scores))
    if (sig!=source() or ticks!=56533 or walks!=63 or
            actual!=st.jsonfile(st.HERE/'mobile.json')['scores']['conservative_turn']):
        raise ValueError('Mobile scores changed')
    st.dump(st.HERE/'live.json',dict(source=sig,walks=walks,ticks=ticks,position_difference_m=maximum,
                                    weight_difference=peak,scores=actual))
    print(walks,ticks,maximum,peak,actual['pass5'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
