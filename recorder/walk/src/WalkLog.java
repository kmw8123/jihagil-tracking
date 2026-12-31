package kr.jihagil.recorder;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;

/** One process-private spool. Only fully closed logs are published to Downloads. */
final class WalkLog implements Closeable {
    final File dir;
    final String id;
    private final BufferedWriter imu, location, wifi, marks;
    private final Map<String,Long> last = new HashMap<>();
    private long flushAt;
    volatile long count;
    volatile long lastReceipt;
    boolean synthetic;
    volatile boolean acceleration, gyro;
    private static final String[] FILES = {"session.json","imu.csv","location.csv","pose.csv",
        "pose_clock.csv","wifi_summary.csv","events.csv"};

    WalkLog(File root) throws IOException {
        id=UUID.randomUUID().toString().replace("-","");
        dir=new File(root,id);
        if(!dir.mkdirs()) throw new IOException("spool");
        imu=file("imu.csv","t_ns,recv_ns,kind,x,y,z");
        location=file("location.csv","t_ns,recv_ns,provider,lat,lon,accuracy_m");
        wifi=file("wifi_summary.csv","t_ns,recv_ns,count_24,count_5,count_6,strongest_dbm");
        marks=file("events.csv","t_ns,kind");
        meta(0,"interrupted","PENDING");
    }
    private BufferedWriter file(String name,String header)throws IOException {
        BufferedWriter w=Files.newBufferedWriter(new File(dir,name).toPath(), StandardCharsets.UTF_8,StandardOpenOption.CREATE_NEW);
        w.write(header+"\n");w.flush();return w;
    }
    private boolean accept(String key,long time,long recv) {
        if(time<0||time>recv||time<=last.getOrDefault(key,-1L))return false;
        last.put(key,time);lastReceipt=Math.max(lastReceipt,recv);return true;
    }
    void sensor(String kind,long t,long recv,float x,float y,float z)throws IOException {
        if(!Float.isFinite(x)||!Float.isFinite(y)||!Float.isFinite(z)||!accept(kind,t,recv))return;
        imu.write(t+","+recv+","+kind+","+x+","+(kind.equals("baro")?",":y+","+z)+"\n");
        if(kind.equals("acc"))acceleration=true;
        if(kind.equals("gyro"))gyro=true;
        count++;
        if(recv>=flushAt){
            imu.flush();location.flush();wifi.flush();marks.flush();flushAt=recv+1000000000L;
        }
    }
    void fix(String provider,long t,long recv,double lat,double lon,float accuracy)throws IOException {
        if(!Double.isFinite(lat)||!Double.isFinite(lon)||Math.abs(lat)>90||Math.abs(lon)>180||
           !Float.isFinite(accuracy)||accuracy<=0||!accept(provider,t,recv))return;
        location.write(t+","+recv+","+provider+","+lat+","+lon+","+accuracy+"\n");
    }
    void radio(long t,long recv,int a,int b,int c,int best)throws IOException {
        if(accept("wifi",t,recv))wifi.write(t+","+recv+","+a+","+b+","+c+","+best+"\n");
    }
    void mark(long t)throws IOException {marks.write(t+",waypoint\n");marks.flush();}
    public void close()throws IOException {
        try(BufferedWriter i=imu;BufferedWriter g=location;BufferedWriter w=wifi;BufferedWriter m=marks){}
    }
    void meta(long duration,String status,String ar)throws IOException {
        String data="{\"schema\":\"jihagil.walk.v2\",\"platform\":\"android\",\"session_id\":\""+id+
            "\",\"duration_ns\":"+duration+",\"synthetic\":"+synthetic+",\"status\":\""+status+"\",\"ar_status\":\""+
            ar.replaceAll("[^A-Za-z0-9_]","_")+"\",\"has_acc\":"+acceleration+",\"has_gyro\":"+gyro+"}\n";
        Path pending=new File(dir,"session.tmp").toPath();
        Files.write(pending,data.getBytes(StandardCharsets.UTF_8));
        Files.move(pending,new File(dir,"session.json").toPath(),StandardCopyOption.REPLACE_EXISTING);
    }
    static void archive(File directory, OutputStream sink)throws IOException {
        try(ZipOutputStream stream=new ZipOutputStream(new BufferedOutputStream(sink,65536))){
            stream.setLevel(2);
            for(String name:FILES){
                File f=new File(directory,name);
                if(!f.isFile()){
                    if(name.equals("pose_clock.csv"))continue;
                    if(!name.equals("pose.csv"))throw new IOException("missing "+name);
                }
                ZipEntry e=new ZipEntry(name);e.setTime(315532800000L);
                stream.putNextEntry(e);
                if(f.isFile())Files.copy(f.toPath(),stream);
                else stream.write("t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason\n".getBytes(StandardCharsets.UTF_8));
                stream.closeEntry();
            }
        }
    }
    static void clearPublished(File dir) {
        for(String name:FILES)new File(dir,name).delete();
        dir.delete();
    }
}
