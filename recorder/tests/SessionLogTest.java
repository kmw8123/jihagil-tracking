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
        assert !s.rotation(1,1,new float[]{0,0,0},3);
        assert s.stats[ROT].state==State.DISABLED;
        assert !s.magnetic(1,1,new float[]{11,22,33},3);
        assert s.stats[MAG].state==State.DISABLED&&!new File(folder,"magnetic.csv").exists();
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
        SessionLog pose=new SessionLog(folder,0,0,true);
        assert !pose.magnetic(1,1,new float[]{11,22,33},3);
        assert pose.stats[MAG].state==State.DISABLED&&!new File(folder,"magnetic.csv").exists();
        pose.stats[GPS].state=State.DISABLED;
        assert pose.rotation(0,ms(2),new float[]{0,0,0},0);
        assert pose.imu(ACC,ms(1),ms(3),1f,2f,9.8f,2);
        assert !pose.rotation(0,ms(4),new float[]{0,0,0},3);
        assert !pose.rotation(ms(10),ms(11),new float[]{Float.NaN,0,0},3);
        assert !pose.rotation(ms(11),ms(12),new float[]{1,1,1},3);
        assert !pose.rotation(ms(12),ms(13),new float[]{0,0},3);
        assert pose.rotation(ms(20),ms(520),new float[]{.1f,-.2f,.3f,.9f,.4f},3);
        assert pose.rotation(ms(40),ms(541),new float[]{0,1,0},2);
        assert pose.rotation(ms(3040),ms(3045),new float[]{0,0,-1},2);
        assert pose.stats[ROT].count==4&&pose.stats[ROT].rejected==4;
        assert pose.stats[ROT].maxGap==ms(3000);
        pose.point(ms(3050),1,2);
        pose.finish(ms(3200),false,false);
        SessionLog.export(folder,new FileOutputStream(new File(args[0],"pose.zip")));
        assert discard(folder);
        for(State state:new State[]{State.ABSENT,State.WAIT,State.FAILED}){
            SessionLog empty=new SessionLog(folder,0,0,true);
            empty.stats[ROT].state=state;
            assert empty.gps(ms(5),ms(15),1.1,2.2,8f);
            empty.finish(ms(1000),false,false);
            SessionLog.export(folder,new FileOutputStream(new File(args[0],state.name()+".zip")));
            assert discard(folder);
        }
        for(boolean rotate:new boolean[]{false,true}){
            SessionLog field=new SessionLog(folder,0,0,rotate,true);
            field.stats[GPS].state=State.DISABLED;
            assert field.stats[MAG].state==State.WAIT;
            assert !field.magnetic(-1,0,new float[]{1,2,3},1);
            assert !field.magnetic(0,1,null,1);
            assert !field.magnetic(0,1,new float[]{1,2},1);
            assert !field.magnetic(0,1,new float[]{Float.NaN,1,0},1);
            assert !field.magnetic(0,1,new float[]{0,Float.NEGATIVE_INFINITY,0},1);
            assert !field.magnetic(0,1,new float[]{0,1,Float.POSITIVE_INFINITY},1);
            assert !field.magnetic(1,0,new float[]{0,1,2},1);
            float[] value={12f,-16f,15f};
            for(int j=0;j<100;j++){
                long t=ms(20L*j);
                assert field.imu(ACC,t,t+ms(1),0,0,9.81f,3);
                assert field.imu(GYRO,t,t+ms(2),0,0,0,3);
                assert field.magnetic(t,t+ms(8),value,j==0?-1:3);
                assert field.rotation(t,t+ms(4),new float[]{0,0,0},3)==rotate;
            }
            assert !field.magnetic(ms(1980),ms(1989),value,3);
            assert !field.magnetic(ms(1981),ms(1987),value,3);
            assert field.magnetic(ms(2000),ms(2500),new float[]{-20,30,40},2);
            assert field.magnetic(ms(2020),ms(2521),new float[]{20,30,-40},0);
            assert field.stats[MAG].count==102&&field.stats[MAG].rejected==9;
            assert field.stats[MAG].maxGap==ms(20);
            field.point(ms(2600),2,3);
            field.finish(ms(3000),true,false);
            assert !field.magnetic(ms(3000),ms(3001),value,3);
            SessionLog.export(folder,new FileOutputStream(new File(args[0],rotate?"both.zip":"field.zip")));
            assert discard(folder);
        }
        for(State state:new State[]{State.ABSENT,State.WAIT,State.FAILED}){
            SessionLog missing=new SessionLog(folder,0,0,true,true);
            missing.stats[MAG].state=state;
            missing.stats[GPS].state=State.DISABLED;
            assert missing.rotation(0,ms(4),new float[]{0,0,0},3);
            assert missing.imu(ACC,0,ms(1),0,0,9.81f,3);
            missing.finish(ms(1000),false,false);
            SessionLog.export(folder,new FileOutputStream(new File(args[0],"field-"+state.name()+".zip")));
            assert discard(folder);
        }
        SessionLog bad=new SessionLog(folder,0,0);
        bad.finish(ms(5),false,true);
        SessionLog.export(folder,new FileOutputStream(new File(args[0],"bad.zip")));
        assert discard(folder);
        System.out.println("Java logger tests passed");
    }
}
