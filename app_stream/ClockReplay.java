package kr.stationguide.walk;

import java.io.*;
import java.util.*;

// Development-only stream. No location, file, route, identity or native permission.
public final class ClockReplay {
    private static void publish(MotionClock.Batch batch) {
        StringBuilder b=new StringBuilder("[").append(batch.untilNs).append(",[");
        boolean first=true;
        for(MotionClock.Row r:batch.rows){
            if(!first)b.append(',');
            first=false;
            b.append('[').append(r.t).append(',').append(r.recv).append(",\"")
             .append(r.channel).append("\",[");
            for(int i=0;i<r.data.length;i++){
                if(i>0)b.append(',');
                b.append((double)r.data[i]);
            }
            b.append("]]");
        }
        System.out.println(b.append("]]"));
    }
    public static void main(String[] args) throws Exception {
        final long start=287654321009876L;
        BufferedReader br=new BufferedReader(new InputStreamReader(System.in,"UTF-8"));
        MotionClock clock=new MotionClock(start);
        long cutoff=100000000L;
        for(String s;(s=br.readLine())!=null;){
            if(s.equals("end")){
                while(cutoff<=8100000000L){publish(clock.take(start+cutoff));cutoff+=100000000L;}
                clock.close();
                clock=new MotionClock(start);
                cutoff=100000000L;
                continue;
            }
            String[] part=s.split(" ");
            long time=Long.parseLong(part[0]),recv=time+5000000L;
            int id=Integer.parseInt(part[1]);
            while(recv>cutoff){publish(clock.take(start+cutoff));cutoff+=100000000L;}
            float[] data=new float[part.length-2];
            for(int j=2;j<part.length;j++)data[j-2]=Float.parseFloat(part[j]);
            if(!clock.add(id,start+time,start+recv,data))throw new IllegalArgumentException("Sensor row");
        }
    }
}
