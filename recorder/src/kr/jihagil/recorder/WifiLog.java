package kr.jihagil.recorder;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.regex.Pattern;
import java.util.zip.*;
import javax.crypto.Mac;

/** Sidecar only. The v1-v3 sensor archive remains byte-format compatible. */
final class WifiLog {
    static final String DATA="wifi.csv", META="wifi-meta.json";
    static final String HEADER="t_ns,recv_ns,ap_tag,rssi_dbm,frequency_mhz\n";
    private static final Pattern ADDRESS=Pattern.compile("[0-9a-f]{2}(:[0-9a-f]{2}){5}");
    private static final char[] HEX="0123456789abcdef".toCharArray();
    private final HashMap<String,Long> last=new HashMap<>();
    private final SessionLog session;
    private final BufferedWriter file;
    private final long origin;
    private long latest=-1;
    private boolean closed;
    enum State {WAIT,ON,DISABLED,NO_PERMISSION,ABSENT,FAILED}
    volatile State state=State.WAIT;
    volatile int requests,refused,results,accepted,rejected;

    WifiLog(SessionLog session,long origin) throws IOException {
        this.origin=origin;
        this.session=session;
        file=Files.newBufferedWriter(new File(session.dir,DATA).toPath(),StandardCharsets.UTF_8,
            StandardOpenOption.CREATE_NEW,StandardOpenOption.WRITE);
        file.write(HEADER);
    }

    // Only the HMAC reaches the de-duplication index and disk. Never use a
    // deterministic unkeyed fallback if the Android Keystore is unavailable.
    private static String tag(Mac mac,String raw){
        if(raw==null)return null;
        String id=raw.toLowerCase(Locale.ROOT);
        if(!ADDRESS.matcher(id).matches()||id.equals("02:00:00:00:00:00")||
            id.equals("00:00:00:00:00:00")||(Character.digit(id.charAt(1),16)&1)!=0)return null;
        byte[] digest=mac.doFinal(("jihagil/wifi/v1/"+id).getBytes(StandardCharsets.US_ASCII));
        char[] buf=new char[32];
        for(int i=0;i<16;i++){
            int x=digest[i]&255;
            buf[2*i]=HEX[x>>4];buf[2*i+1]=HEX[x&15];
        }
        return new String(buf);
    }

    boolean add(Mac mac,long timestampUs,long receivedNs,String raw,int dbm,int mhz) throws IOException {
        if(closed)return false;
        long recv=receivedNs-origin;
        if(timestampUs<=0||timestampUs>receivedNs/1000L||receivedNs<origin||recv<latest||
           dbm>=0||dbm< -127||mhz<2000||mhz>71000){rejected++;return false;}
        long t=timestampUs*1000L-origin;
        if(t<0||recv-t>5000000000L){rejected++;return false;}
        String token=tag(mac,raw);
        if(token==null||last.getOrDefault(token,-1L)>=t){rejected++;return false;}
        file.write(t+","+recv+","+token+","+dbm+","+mhz+"\n");
        last.put(token,t);
        latest=recv;accepted++;state=State.ON;
        return true;
    }

    void flush() throws IOException {file.flush();}
    void finish(long elapsed) throws IOException {
        if(closed)return;
        closed=true;
        file.close();last.clear();
        // Only mark an archive available once the observation stream has closed.
        if(latest>elapsed||elapsed<0)throw new IOException("Invalid Wi-Fi duration");
        String meta="{\"schema\":\"jihagil.wifi.v1\",\"session\":\""+session.id+
            "\",\"clock\":\"elapsedRealtimeNanos_relative\",\"duration_ns\":"+elapsed+
            ",\"state\":\""+state.name()+"\",\"requests\":"+requests+",\"refused\":"+refused+
            ",\"results\":"+results+",\"accepted\":"+accepted+",\"rejected\":"+rejected+"}\n";
        File pending=new File(session.dir,META+".tmp");
        Files.write(pending.toPath(),meta.getBytes(StandardCharsets.UTF_8));
        Files.move(pending.toPath(),new File(session.dir,META).toPath());
    }

    static void export(File dir,OutputStream target) throws IOException {
        if(target==null)throw new IOException("No output");
        try(ZipOutputStream out=new ZipOutputStream(new BufferedOutputStream(target))){
            for(String name:new String[]{META,DATA}){
                ZipEntry entry=new ZipEntry(name);
                entry.setTime(315532800000L);
                out.putNextEntry(entry);
                Files.copy(new File(dir,name).toPath(),out);
                out.closeEntry();
            }
        }
    }
}
