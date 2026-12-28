package kr.stationguide.walk;

import java.util.Arrays;

public final class MotionClockTest {
    static int checks;
    static void check(boolean value) {
        checks++;
        if(!value)throw new AssertionError("check "+checks);
    }
    static void rejects(Runnable action) {
        try {action.run();}
        catch(IllegalStateException expected){check(true);return;}
        throw new AssertionError("Clock unexpectedly accepted");
    }
    public static void main(String[] args) {
        long t=12345678901234567L;
        MotionClock c=new MotionClock(t);
        float[] a={1,2,9.8f};
        check(c.fix(t-1,t)==null&&c.fix(t+2,t+1)==null);
        check(Arrays.equals(c.fix(t+2,t+5),new long[]{2,5}));
        check(!c.add(0,t-1,t,a)&&!c.add(0,t+2,t+1,a));
        check(c.add(0,t,t+2,a));
        a[0]=99f;
        check(c.add(1,t,t+2,a));
        check(!c.add(0,t,t+4,a)&&!c.add(0,t+1,t+1,a));
        check(!c.add(0,t+2,t+5,new float[]{Float.NaN,2,3}));
        check(!c.add(2,t,t+5,new float[]{1,1,1,1}));
        check(c.add(2,t,t+5,new float[]{0,0,0}));
        check(c.add(2,t+1,t+6,new float[]{0,0,0,-1,5}));
        check(!c.add(3,t,t+6,new float[]{100000}));
        check(c.add(3,t,t+6,new float[]{1000}));
        rejects(()->c.take(t+5));
        MotionClock.Batch b=c.take(t+100000000);
        check(b.untilNs==100000000&&b.rows.size()==5);
        check(b.rows.get(0).channel.equals("acc")&&b.rows.get(0).data[0]==1);
        check(b.rows.get(1).channel.equals("gyro")&&b.rows.get(1).recv==2);
        check(b.rows.get(2).channel.equals("rotation")&&b.rows.get(2).data[3]==1);
        check(b.rows.get(3).data.length==4&&b.rows.get(3).data[3]==-1);
        check(b.rows.get(4).channel.equals("baro")&&b.rows.get(4).data[0]==100000f);
        rejects(()->c.take(t+b.untilNs));
        check(!c.add(0,t+10,t+b.untilNs,a));
        check(c.add(0,t+10,t+b.untilNs+1,a));
        MotionClock.Batch late=c.take(t+200000000);
        check(late.rows.get(0).t==10&&late.rows.get(0).recv>b.untilNs);
        check(c.take(t+300000000).rows.isEmpty());
        c.close();
        check(!c.add(1,t+400000000,t+400000000,a)&&c.fix(t,t)==null);
        rejects(()->c.take(t+500000000));
        MotionClock next=new MotionClock(t+500000000);
        check(!next.add(0,t+300000000,t+600000000,a));
        for(int i=0;i<MotionClock.MAX_ROWS;i++)
            if(!next.add(0,t+500000000+i,t+500000000+i,a))throw new AssertionError();
        rejects(()->next.add(0,t+600000000,t+600000000,a));
        System.out.println("MotionClock assertions passed: "+checks);
    }
}
