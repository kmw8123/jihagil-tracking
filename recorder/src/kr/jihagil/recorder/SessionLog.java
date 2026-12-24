package kr.jihagil.recorder;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * Single writer. The Android adapter converts the monotonic clock to these
 * elapsed offsets. No wall clock, hardware ID, station or absolute time.
 */
final class SessionLog {
    static final int ACC=0, GYRO=1, BARO=2, GPS=3, LABEL=4, MODE=5, ROT=6, MAG=7;
    static final String[] NAMES={"acc","gyro","baro","gps","labels","modes","rotation","magnetic"};
    static final String[] HEADERS={
        "t_ns,recv_ns,x,y,z,accuracy",
        "t_ns,recv_ns,x,y,z,accuracy",
        "t_ns,recv_ns,pressure_pa,accuracy",
        "t_ns,recv_ns,latitude,longitude,accuracy_m",
        "t_ns,point_id,kind",
        "t_ns,carry,motion",
        "t_ns,recv_ns,x,y,z,accuracy",
        "t_ns,recv_ns,x,y,z,accuracy"
    };
    static final String[] CARRY={"hand","pocket","other"};
    static final String[] MOTION={"walk","run","still","stairs","escalator","elevator","other"};
    static final String[] KIND={"waypoint","entrance","gate","connector_entry","landing","platform","turn"};
    enum State { WAIT, ON, DISABLED, NO_PERMISSION, ABSENT, FAILED }
    static final class Stats {
        volatile long count, rejected, last=-1, recv=-1, maxGap;
        volatile double quality;
        volatile State state=State.WAIT;
    }
    final File dir;
    final String id;
    final boolean rotationEnabled, magneticEnabled;
    final Stats[] stats=new Stats[NAMES.length];
    private final BufferedWriter[] files=new BufferedWriter[NAMES.length];
    private long flushed,latestNs;
    private boolean closed;

    SessionLog(File folder,int carry,int motion) throws IOException {
        this(folder,carry,motion,false);
    }

    SessionLog(File folder,int carry,int motion,boolean recordRotation) throws IOException {
        this(folder,carry,motion,recordRotation,false);
    }

    SessionLog(File folder,int carry,int motion,boolean recordRotation,boolean recordMagnetic) throws IOException {
        rotationEnabled=recordRotation;
        magneticEnabled=recordMagnetic;
        dir=folder;
        if(!dir.mkdir())throw new IOException("Session already exists or storage unavailable");
        id=UUID.randomUUID().toString().replace("-","").substring(0,16);
        try{
            for(int i=0;i<NAMES.length;i++){
                stats[i]=new Stats();
                if(!enabled(i)){stats[i].state=State.DISABLED;continue;}
                files[i]=Files.newBufferedWriter(new File(dir,NAMES[i]+".csv").toPath(),StandardCharsets.UTF_8);
                files[i].write(HEADERS[i]+"\n");
            }
            writeMeta(false,0,"partial");
            mode(0,carry,motion);
            flush(0);
        }catch(IOException|RuntimeException e){
            closeAll();throw e;
        }
    }

    private boolean enabled(int channel){
        return (channel!=ROT||rotationEnabled)&&(channel!=MAG||magneticEnabled);
    }

    // Do not impute stale, missing or out-of-order values. Each channel keeps
    // its own cadence. Future samples may never enter an earlier inference.
    private boolean sample(int channel,long t,long recv,String values,double quality) throws IOException {
        if(closed)return false;
        Stats s=stats[channel];
        if(values==null||t<0||recv<t||t<=s.last||recv<s.recv){
            s.rejected++;return false;
        }
        files[channel].write(t+","+recv+","+values+"\n");
        if(s.last>=0)s.maxGap=Math.max(s.maxGap,t-s.last);
        s.state=State.ON;s.quality=quality;s.recv=recv;s.last=t;s.count++;
        latestNs=Math.max(latestNs,recv);
        if(recv-flushed>=1000000000L)flush(recv);
        return true;
    }

    boolean imu(int channel,long t,long recv,float x,float y,float z,int quality) throws IOException {
        if(channel!=ACC&&channel!=GYRO)throw new IllegalArgumentException("IMU only");
        String values=Float.isFinite(x)&&Float.isFinite(y)&&Float.isFinite(z)
            ?x+","+y+","+z+","+quality:null;
        return sample(channel,t,recv,values,quality);
    }

    boolean pressure(long t,long recv,float hPa,int quality) throws IOException {
        float pa=hPa*100f;
        return sample(BARO,t,recv,Float.isFinite(pa)&&pa>0?pa+","+quality:null,quality);
    }

    boolean magnetic(long t,long recv,float[] vector,int quality) throws IOException {
        if(!magneticEnabled)return false;
        // Preserve the calibrated device axes in microtesla exactly as reported.
        String values=null;
        if(vector!=null&&vector.length>=3){
            float x=vector[0],y=vector[1],z=vector[2];
            if(Float.isFinite(x)&&Float.isFinite(y)&&Float.isFinite(z))
                values=x+","+y+","+z+","+quality;
        }
        return sample(MAG,t,recv,values,quality);
    }

    boolean rotation(long t,long recv,float[] vector,int quality) throws IOException {
        if(!rotationEnabled)return false;
        // Only the vector part of Android's unit quaternion. The optional
        // scalar and heading accuracy are not substitutes for the three axes.
        String values=null;
        if(vector!=null&&vector.length>=3){
            float x=vector[0],y=vector[1],z=vector[2];
            double norm2=(double)x*x+(double)y*y+(double)z*z;
            if(norm2<1.003)values=x+","+y+","+z+","+quality;
        }
        return sample(ROT,t,recv,values,quality);
    }

    boolean gps(long t,long recv,double lat,double lon,float accuracy) throws IOException {
        String values=Math.abs(lat)<=90&&Math.abs(lon)<=180&&Float.isFinite(accuracy)&&accuracy>0
            ?lat+","+lon+","+accuracy:null;
        return sample(GPS,t,recv,values,accuracy);
    }

    private void mark(int channel,long t,String data) throws IOException {
        if(closed)throw new IOException("Session closed");
        Stats s=stats[channel];
        if(t<0||t<s.last)throw new IOException("Backward manual timestamp");
        files[channel].write(t+","+data+"\n");
        s.last=t;s.count++;
        latestNs=Math.max(latestNs,t);
    }
    void mode(long t,int carry,int motion) throws IOException {
        mark(MODE,t,CARRY[carry]+","+MOTION[motion]);
    }
    void point(long t,int id,int kind) throws IOException {
        if(id<1||id>999999)throw new IllegalArgumentException("Invalid point");
        mark(LABEL,t,id+","+KIND[kind]);
        flush(t);
    }

    private void flush(long at) throws IOException {
        for(BufferedWriter w:files)if(w!=null)w.flush();
        flushed=at;
    }
    private void closeAll() throws IOException {
        closed=true;
        IOException problem=null;
        for(BufferedWriter w:files)if(w!=null)try{w.close();}catch(IOException e){problem=e;}
        if(problem!=null)throw problem;
    }
    void finish(long elapsed,boolean background,boolean failed) throws IOException {
        if(closed)return;
        closeAll();
        writeMeta(!failed,Math.max(elapsed,latestNs),failed?"io_error":background?"background":"user");
    }

    private void writeMeta(boolean complete,long duration,String reason) throws IOException {
        StringBuilder b=new StringBuilder("{\n  \"schema\":\"jihagil.recorder.");
        b.append(magneticEnabled?"v3":rotationEnabled?"v2":"v1").append("\",\n");
        b.append("  \"session\":\"").append(id).append("\",\n");
        b.append("  \"clock\":\"elapsedRealtimeNanos_relative\",\n");
        b.append("  \"complete\":").append(complete).append(",\n");
        b.append("  \"duration_ns\":").append(duration).append(",\n");
        b.append("  \"stop\":\"").append(reason).append("\",\n");
        b.append("  \"channels\":{\n");
        for(int i=0;i<NAMES.length;i++){
            if(!enabled(i))continue;
            Stats s=stats[i];
            if(i>0)b.append(",\n");
            b.append("    \"").append(NAMES[i]).append("\":{");
            if(i<4||i==ROT||i==MAG)b.append("\"state\":\"").append(s.state.name()).append("\",");
            b.append("\"count\":").append(s.count).append(",\"rejected\":").append(s.rejected);
            b.append(",\"last_ns\":").append(s.last).append(",\"max_gap_ns\":").append(s.maxGap).append("}");
        }
        b.append("\n  }\n}\n");
        File pending=new File(dir,"meta.tmp");
        Files.write(pending.toPath(),b.toString().getBytes(StandardCharsets.UTF_8));
        Path target=new File(dir,"meta.json").toPath();
        try{
            Files.move(pending.toPath(),target,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE);
        }catch(AtomicMoveNotSupportedException e){
            Files.move(pending.toPath(),target,StandardCopyOption.REPLACE_EXISTING);
        }
    }

    static void export(File dir,OutputStream destination) throws IOException {
        if(destination==null)throw new IOException("No output");
        try(ZipOutputStream out=new ZipOutputStream(new BufferedOutputStream(destination))){
            for(int i=0;i<=NAMES.length;i++){
                String name=i==NAMES.length?"meta.json":NAMES[i]+".csv";
                // Previous versions and disabled optional channels have no corresponding file.
                if((i==ROT||i==MAG)&&!new File(dir,name).isFile())continue;
                ZipEntry entry=new ZipEntry(name);
                entry.setTime(315532800000L); // Do not embed the time of the trip.
                out.putNextEntry(entry);
                Files.copy(new File(dir,name).toPath(),out);
                out.closeEntry();
            }
        }
    }

    static boolean discard(File dir){
        // This folder is fixed under getNoBackupFilesDir() in RecorderActivity.
        for(String stem:NAMES)new File(dir,stem+".csv").delete();
        new File(dir,"wifi.csv").delete();
        new File(dir,"wifi-meta.json").delete();
        new File(dir,"wifi-meta.json.tmp").delete();
        new File(dir,"meta.tmp").delete();
        new File(dir,"meta.json").delete();
        return dir.delete()||!dir.exists();
    }
}
