package kr.jihagil.recorder;

import java.io.*;
import static kr.jihagil.recorder.SessionLog.*;

/** Synthetic tests for the exact logger class used on Android. No real location traces. */
public final class SessionLogTest {
    static long ms(long n){return n*1000000L;}
    public static void main(String[] args) throws Exception {
        File folder=new File(args[0],"walk");
        SessionLog s=new SessionLog(folder,0,0);
        boolean refused=false;
        try{new SessionLog(folder,0,0);}catch(IOException expected){refused=true;}
        assert refused;
        assert !s.imu(ACC,-2,0,1f,2f,3f,3);
        assert !s.imu(ACC,2,1,1f,2f,3f,3);
        assert !s.imu(ACC,1,1,Float.NaN,2f,3f,3);
        assert !s.pressure(1,2,Float.NEGATIVE_INFINITY,3);
        assert !s.pressure(1,2,0f,3);
        assert !s.gps(0,2,39,181,2f);
        assert !s.gps(0,2,1,2,0f);
        assert !s.gps(0,2,Double.NaN,2,12f);
        assert !s.gps(0,2,-91,2,12f);
        for(int tick=0;tick<6000;tick++){
            long t=ms(20L*tick);
            assert s.imu(ACC,t,t+ms(5),1f,2f,9.81f,3);
            assert s.imu(GYRO,t,t+ms(7),-1.1f,2f,3f,2);
            if(tick%5==0)assert s.pressure(t,t+ms(2),1013.25f,3);
            if(tick%50==0&&(tick<1000||tick>=4000))assert s.gps(t,t+ms(500),1.1,2.2,19.5f);
            if(tick==100)s.point(t,17,1);
            if(tick==200)s.mode(t,1,1);
            if(tick==3500)s.point(t,18,2);
            if(tick==5500)s.point(t,17,4);
        }
        assert !s.imu(GYRO,ms(119980),ms(119990),0,0,0,1);
        assert !s.imu(GYRO,ms(1),ms(119999),0,0,0,1);
        assert s.stats[GYRO].rejected==2;
        assert s.stats[ACC].count==6000&&s.stats[ACC].rejected==3;
        assert s.stats[GPS].count==60&&s.stats[GPS].maxGap==ms(61000);
        assert s.stats[LABEL].count==3;
        assert s.stats[MODE].count==2;
        s.finish(ms(120000),true,false);
        assert !s.gps(ms(123000),ms(124000),1.1,2.2,1.0f);
        s.finish(ms(123000),false,false);
        SessionLog.export(folder,new FileOutputStream(new File(args[0],"test.zip")));
        assert discard(folder);
        SessionLog noGeo=new SessionLog(folder,1,2);
        noGeo.stats[GPS].state=State.DISABLED;
        noGeo.stats[BARO].state=State.ABSENT;
        noGeo.finish(ms(1200),false,false);
        SessionLog.export(folder,new FileOutputStream(new File(args[0],"nogps.zip")));
        assert discard(folder);
        SessionLog bad=new SessionLog(folder,0,0);
        bad.finish(ms(5),false,true);
        SessionLog.export(folder,new FileOutputStream(new File(args[0],"bad.zip")));
        assert discard(folder);
        System.out.println("Java logger tests passed");
    }
}
