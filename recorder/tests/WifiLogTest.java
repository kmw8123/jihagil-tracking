package kr.jihagil.recorder;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;
import javax.crypto.*;

/** Generated test packets only. Uses ephemeral keys and no network or device. */
public final class WifiLogTest {
    static Mac signer() throws Exception {
        Mac m=Mac.getInstance("HmacSHA256");
        m.init(KeyGenerator.getInstance("HmacSHA256").generateKey());
        return m;
    }
    public static void main(String[] args) throws Exception {
        File root=new File(args[0]);
        File dir=new File(root,"wifi-check");
        Mac key=signer();
        long base=100000000000L;
        long us=base/1000L;
        String a="0a:ff:00:11:22:33",b="0a:ff:00:11:22:44";
        String token=null;
        for(int i=0;i<3;i++){
            SessionLog session=new SessionLog(dir,0,0,i==1,i==2);
            session.stats[SessionLog.GPS].state=SessionLog.State.DISABLED;
            WifiLog log=new WifiLog(session,base);
            Mac m=i==2?signer():key;
            log.requests=2;log.refused=1;log.results=3;
            assert log.add(m,us+2,base+9000,a,-62,2412);
            assert log.add(m,us+1,base+9000,b,-72,5200);
            assert !log.add(m,us+2,base+9000,a.toUpperCase(Locale.ROOT),-69,2412);
            assert !log.add(m,us+1,base+15000,a,-60,2412);
            assert !log.add(m,us+50,base+15000,a,-65,2412);
            assert !log.add(m,us-1,base+15000,a,-65,2412);
            assert !log.add(m,us+4,base+8000,a,-65,2412);
            for(String bad:new String[]{null,"","-","00:00:00:00:00:00","02:00:00:00:00:00","ff:ff:ff:ff:ff:ff"}){
                assert !log.add(m,us+3,base+15000,bad,-61,2412);
            }
            assert !log.add(m,us+4,base+15000,a,0,2412);
            assert !log.add(m,us+4,base+15000,a,-61,0);
            assert log.add(m,us+30,base+5000030000L,a,-61,2412);
            assert !log.add(m,us+31,base+5000031001L,a,-61,2412);
            log.finish(6000000000L);
            session.finish(6000000000L,false,false);
            assert !log.add(m,us+40,base+5000040000L,a,-61,2412);
            List<String> lines=Files.readAllLines(new File(dir,WifiLog.DATA).toPath(),StandardCharsets.UTF_8);
            assert lines.size()==4;
            assert !lines.toString().contains(":");
            String first=lines.get(1).split(",")[2];
            assert first.matches("[0-9a-f]{32}") && first.equals(lines.get(3).split(",")[2]);
            assert !first.equals(lines.get(2).split(",")[2]);
            if(i==0)token=first;
            else assert first.equals(token)==(i==1);
            SessionLog.export(dir,new FileOutputStream(new File(root,"sensors-"+i+".zip")));
            WifiLog.export(dir,new FileOutputStream(new File(root,"wireless-"+i+".zip")));
            assert SessionLog.discard(dir);
        }
        System.out.println("Wi-Fi logger checks passed");
    }
}
