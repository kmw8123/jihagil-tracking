package kr.jihagil.recorder;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;
public class WalkLogTest {
    public static void main(String[] args)throws Exception{
        File root=new File(args[0]);
        WalkLog session=new WalkLog(root);
        session.synthetic=true;
        long base=124000000000L;
        try(ArPoseLog ar=new ArPoseLog(session.dir,base)){
            session.sensor("acc",-1,0,0,0,0);
            session.sensor("acc",1,0,0,0,0);
            for(int n=0;n<1600;n++){
                long ns=10000000L*n;
                long r=ns+1000000L;
                session.sensor("acc",ns,r,(float)(.1*Math.sin(n)),9.81f,0);
                session.sensor("gyro",ns,r,0,0,0);
                session.sensor("gyro",ns,r,0,0,0);
                if(n%10==0)session.sensor("baro",ns,r,1012f,0,0);
                if(n%100==0)session.fix("fused",ns,r,0,0,4);
                if(n%4==0)ar.append(ns+base,ns+base,base+r,base+r,true,
                    "tracking","",new float[]{0,0,-n/100f,0,0,0,1});
            }
            session.mark(1000000000L);
        }
        assert session.count==3360:session.count;
        session.close();session.meta(16000000000L,"complete","TRACKING");
        File zip=new File(root,"android-synthetic.zip");
        WalkLog.archive(session.dir,new FileOutputStream(zip));
        try(ZipFile z=new ZipFile(zip)){assert z.size()==7;assert z.getEntry("pose.csv").getSize()>5000;}
        WalkLog empty=new WalkLog(root);
        empty.close();
        WalkLog.archive(empty.dir,new ByteArrayOutputStream());
        System.out.println("Android walk archive, duplicate times, AR stream and sensor-only fallback passed");
    }
}
