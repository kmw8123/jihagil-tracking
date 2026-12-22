"""From a single 2018 launch and raw sensor observations to both station score inputs."""
import numpy as np
from heldout_sources import ipin2018 as dataset
from recorder_channels import replay as rec
from step_vector.run import vector
from fix_trust import validate as trust
from signal_match import extract,features
from slot_signal import extract as slots
from slot_signal.validate import apply_guard,load_config
from radio_budget import run as budget
from walking_signal import radio
from gap_control import prepare as gp
from route_lattice import predict as lattice,joint
from passage_match import predict as pp,join,selection
from aihub71420 import timing,transfer_data

YEAR='2018'


def prepare():
    index={}
    for _,data in extract.records(YEAR,'train'):
        slots.packets(data,index,True)
    return dict(index=index,config=load_config(),grid=gp.original(YEAR),
                compass=gp.asset(YEAR,'field'),refine=gp.assets(YEAR),lattice=lattice.weights(YEAR),
                passage=pp.weights(YEAR,'dense'),stations=timing.station_models()[0],
                surveyed=timing.load_map(YEAR))


def raw(bank,blob):
    x=dataset.parse(blob)
    if x['POSI'].shape!=(1,4):
        raise ValueError('Expected one launch')
    start=x.pop('POSI')[0]
    signals,rot=rec.sensors(x,True,True)
    g,links=rec.geo(YEAR)
    o=rec.encode(signals,start[0])
    d=rec.channels(signals,o,start,g,rot)
    direct=rec.variants(o,d,rot)[0]['direct']
    v=vector(direct)
    gps=trust.predict(d['t'],d['gps'],v,d['ref'],d['floor'],trust.assets(YEAR)[0],
                      trust.load(trust.HERE/'trust.npz'))[0]
    c,e=(dict(q,gps=gps) for q in (d,direct))
    route=rec.atlas(YEAR)
    first,second=(rec.locate(a,g,links,start[3],atlas=route,**rec.xy_options())[0] for a in (c,e))
    chosen=rec.fuse(first,second,rec.infer(rec.feats(first,second,c,e,g),rec.weights()))
    prior=rec.stable(chosen,d['t'],start[0],d['ref'],v)
    delta=apply_guard(o,v,*bank['config'])
    t=d['t']
    aux=extract.parse(blob,YEAR)
    packet=slots.compress(slots.packets(blob,bank['index'],False)[0],aux['MAGN'])
    obs=features.build(t,x['ACCE'],aux)
    q,ok=obs['combined']
    base=bank['grid'][0]['base']
    pts=base[1]
    values=dict(t=t,v=v,delta=delta,ref=np.asarray(d['ref']),pressure=bool(np.isfinite(o['p'][0])),
                pts=pts,start=start,origin=rec.geo(YEAR)[0]['origin'])
    full,_=budget.stream(values,prior,x['ACCE'],aux,packet,bank['grid'],o['turn'],YEAR in budget.YEARS)
    m,valid=obs['field']
    cells,p=radio.likelihood(bank['compass'],(radio.causal(m,v,'field'),valid))
    blank=dict(values,prior=prior,pts=cells,p=p,take=np.zeros(len(t),bool),active=delta)
    blank['z']=gp.isolated(dict(blank,v=delta),cells,p)
    return dict(full=full,none=blank),x,aux,packet,m[:,:3].astype('f4'),valid


def generate(bank,mode,q,aux,packet,field,valid):
    t=q['t']
    use=mode=='full'
    def signals(keys):
        if use:
            return gp.events(packet,t,keys)
        return np.zeros((len(t),len(keys)),'f4')
    atlas,nets=bank['refine']
    prior=gp.models((YEAR,),q)['supported']
    reception,on=gp.encode(signals(atlas.data['keys']))
    features_at_t=dict(wifi=reception,radio=on,field=field,mag=valid)
    shifts=gp.corrections(q,prior,features_at_t,atlas,nets)
    z=gp.select(q,prior,shifts)['slight']
    heard=features.wifi(t,aux['WIFI'],aux['MAGN'])[1] if use else np.zeros(len(t),bool)
    d=dict(q,z=z,anchor=q['z'],radio=heard,mag=valid,raw=prior)
    pyramid,net=bank['lattice']
    scan=dict(packet=signals(pyramid.data['keys']),field=field,mag=valid)
    bands=lattice.propose(d,scan,pyramid,net)
    survey,model=bank['passage']
    v=d['active']
    seq=pp.series(v,field,valid,signals(survey['keys']))
    r=pp.rank(survey,model,seq,d['prior'],v,d['take'])
    before=join.target(d,joint.mix(d,bands)['ramp'],r)
    target=selection.choose(heard,selection.investigate(d,before,bands,r)[0])
    if use:
        ev=transfer_data.scans(packet,aux['MAGN'])
        fix,_=timing.measurements(ev,t,bank['stations'],*bank['surveyed'])
    else:
        fix=np.full((len(t),4),np.nan)
    goal=timing.apply(d['prior'],v,target,d['take'],fix)
    screen=selection.display(d,bands,goal,policy='momentum')
    out=dict(screen=screen,goal=goal,fix=fix,active=v,take=d['take'],level=d['prior'][:,2],
             heard=heard,prior=d['prior'][:,0]+1j*d['prior'][:,1])
    return out,d


def run(bank,blob):
    arms,x,aux,packet,field,valid=raw(bank,blob)
    inputs={key:generate(bank,key,d,aux,packet,field,valid)[0] for key,d in arms.items()}
    return inputs,arms['full'],x,aux,packet,field,valid
