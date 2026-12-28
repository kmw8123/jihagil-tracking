package kr.stationguide.walk;

import java.util.ArrayList;
import java.util.List;

/** Relative elapsed realtime. Only the Android main looper owns a live instance. */
final class MotionClock {
    static final int ACC=0, GYRO=1, ROTATION=2, BARO=3;
    private static final String[] CHANNELS={"acc","gyro","rotation","baro"};
    static final int MAX_ROWS=256;
    // All counters sent to JS must be exactly representable in a Number.
    static final long MAX_NS=9007199254740991L;
    final long origin;
    private final long[] last={-1,-1,-1,-1};
    private long sealed=-1, received=-1;
    private final ArrayList<Row> rows=new ArrayList<>();
    private boolean closed;

    MotionClock(long origin) {
        if(origin<0)throw new IllegalArgumentException();
        this.origin=origin;
    }
    static final class Row {
        final long t,recv;
        final String channel;
        final float[] data;
        Row(long time,long receipt,int id,float[] copy) {
            t=time;recv=receipt;channel=CHANNELS[id];data=copy;
        }
    }
    static final class Batch {
        final long untilNs;
        final List<Row> rows;
        Batch(long cutoff,List<Row> source) {
            untilNs=cutoff;
            rows=new ArrayList<>(source);
        }
    }

    /** No epoch-to-elapsed conversion and no clamping of a stale/future fix. */
    long[] fix(long measurement,long receipt) {
        if(closed||measurement<origin||receipt<measurement||receipt-origin>MAX_NS)return null;
        return new long[]{measurement-origin,receipt-origin};
    }

    boolean add(int id,long timestamp,long delivery,float[] raw) {
        if(closed||id<0||id>=CHANNELS.length||raw==null||timestamp<origin||delivery<timestamp)return false;
        final long t=timestamp-origin,r=delivery-origin;
        // A late physical timestamp is preserved if received after a flush.
        // PhoneTicks decides whether it missed the model's measurement deadline.
        if(t<=last[id]||r<received||r<=sealed||r>MAX_NS)return false;
        int n=id==BARO?1:id==ROTATION?4:3;
        if(raw.length<(id==ROTATION?3:n))return false;
        float[] data=new float[n];
        for(int k=0;k<Math.min(n,raw.length);k++) {
            if(!Float.isFinite(raw[k]))return false;
            data[k]=raw[k];
        }
        if(id==BARO) {
            data[0]*=100f; // hPa to Pa, matching SessionLog and PhoneTicks
            if(data[0]<25000f||data[0]>115000f)return false;
        }
        if(id==ROTATION) {
            double sq=0;
            for(int k=0;k<3;k++)sq+=(double)data[k]*data[k];
            if(raw.length==3)data[3]=(float)Math.sqrt(Math.max(0,1-sq));
            sq+=(double)data[3]*data[3];
            if(!(sq>.997&&sq<1.003))return false;
        }
        if(rows.size()>=MAX_ROWS)throw new IllegalStateException("Motion backlog");
        rows.add(new Row(t,r,id,data));
        last[id]=t;
        received=r;
        return true;
    }
    Batch take(long now) {
        if(closed||now<origin||now-origin>MAX_NS||now-origin<=sealed||now-origin<received)
            throw new IllegalStateException("Invalid batch boundary");
        sealed=now-origin;
        Batch b=new Batch(sealed,rows);
        rows.clear();
        return b;
    }
    void close() {
        closed=true;
        rows.clear();
    }
}
