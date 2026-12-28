"""Fast reader for this exact checksum-pinned NIST development archive only."""
from struct import pack
from google.protobuf import descriptor_pb2,descriptor_pool,message_factory
from google.protobuf.internal.decoder import _DecodeVarint

from pressure_onset.lift_motion import play


def _format():
    f=descriptor_pb2.FileDescriptorProto(name='motion.proto',syntax='proto2')
    v=f.message_type.add(name='Values')
    v.field.add(name='samples',number=1,type=2,label=3)
    s=f.message_type.add(name='Sensor')
    s.field.add(name='kind',number=1,type=4,label=1)
    s.field.add(name='time',number=2,type=4,label=1)
    s.field.add(name='vector',number=4,type=11,type_name='.Values',label=1)
    m=f.message_type.add(name='Reading')
    m.field.add(name='receipt',number=2,type=4,label=1)
    m.field.add(name='sensor',number=4,type=11,type_name='.Sensor',label=1)
    pool=descriptor_pool.DescriptorPool()
    pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('Reading'))


Reading=_format()


def callbacks(blob,start):
    data=bytearray()
    original=bytearray()
    origin=None
    last=pos=dropped=0
    seen={}
    cur=Reading()
    while pos<len(blob):
        n=blob[pos]
        if n<128:
            pos+=1
        else:
            n,pos=_DecodeVarint(blob,pos)
        end=pos+n
        if end>len(blob) or n>4096:
            raise ValueError('Invalid framing')
        cur.ParseFromString(blob[pos:end])
        pos=end
        sensor=cur.sensor
        k=sensor.kind
        if k not in (1,4,11):
            continue
        recv=(cur.receipt-start)*1000000
        if recv<0:
            continue
        if origin is None:
            origin=sensor.time-recv
        t=sensor.time-origin
        if t<=seen.get(k,-1):
            continue
        seen[k]=t
        last=max(last,recv,t)
        if not 0<=t<=last<86400e9:
            raise ValueError('Unexpected event time')
        v=sensor.vector.samples
        x,y,z=v[0],v[1],v[2]
        if k==11 and len(v)>=4 and v[3]<0:
            x,y,z=-x,-y,-z
        row=pack('<6d',t,last,k,x,y,z)
        if original is not None:
            original.extend(row)
            if len(original)==48*512 and len(seen)==3:
                if play.callbacks(blob[:end],start)[0]!=original:
                    raise ValueError('Reference parser mismatch')
                original=None
        if k==11 and x*x+y*y+z*z>=1.003:
            dropped+=1
            continue
        data.extend(row)
    if original is not None or len(seen)!=3:
        raise ValueError('Incomplete stream')
    return data,dict(kept=len(data)//48,invalidRotation=dropped)
