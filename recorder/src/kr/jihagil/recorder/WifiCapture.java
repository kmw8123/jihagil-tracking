package kr.jihagil.recorder;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.*;
import android.content.pm.PackageManager;
import android.location.LocationManager;
import android.net.wifi.*;
import android.os.*;
import android.provider.Settings;
import android.security.keystore.*;
import java.io.IOException;
import java.security.KeyStore;
import java.util.List;
import javax.crypto.*;

import static kr.jihagil.recorder.WifiLog.State;

/** Started only by explicit per-walk consent. Never blocks sensor callbacks. */
final class WifiCapture {
    private static final String ALIAS="jihagil.wifi.v1";
    private static final long GAP_MS=35000L;
    private static volatile long nextRequest;
    private final Context context;
    private final HandlerThread thread=new HandlerThread("JihagilWifi");
    private final Handler queue;
    private boolean listening;
    private volatile boolean open=true;
    private WifiManager manager;
    private Mac mac;
    final WifiLog log;

    WifiCapture(Context c,SessionLog session,long origin) throws IOException {
        context=c.getApplicationContext();
        log=new WifiLog(session,origin);
        thread.start();
        queue=new Handler(thread.getLooper());
        queue.post(this::start);
    }

    private Mac keystoreMac() throws Exception {
        KeyStore store=KeyStore.getInstance("AndroidKeyStore");
        store.load(null);
        if(!store.containsAlias(ALIAS)){
            KeyGenerator gen=KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_HMAC_SHA256,"AndroidKeyStore");
            gen.init(new KeyGenParameterSpec.Builder(ALIAS,KeyProperties.PURPOSE_SIGN)
                .setKeySize(256).setDigests(KeyProperties.DIGEST_SHA256).build());
            gen.generateKey();
        }
        Mac m=Mac.getInstance("HmacSHA256");
        m.init(store.getKey(ALIAS,null));
        return m;
    }
    private boolean ready(){
        if(!open)return false;
        if(context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)!=PackageManager.PERMISSION_GRANTED){
            log.state=State.NO_PERMISSION;return false;
        }
        if(manager==null){log.state=State.ABSENT;return false;}
        boolean location=Build.VERSION.SDK_INT>=28?
            context.getSystemService(LocationManager.class).isLocationEnabled():
            Settings.Secure.getInt(context.getContentResolver(),Settings.Secure.LOCATION_MODE,0)!=0;
        if(!location||!manager.isWifiEnabled()){log.state=State.DISABLED;return false;}
        return true;
    }
    private void start(){
        if(!open)return;
        try{
            manager=context.getSystemService(WifiManager.class);
            if(!ready())return;
            mac=keystoreMac();
            if(!open)return;
            IntentFilter filter=new IntentFilter(WifiManager.SCAN_RESULTS_AVAILABLE_ACTION);
            if(Build.VERSION.SDK_INT>=33)
                context.registerReceiver(receiver,filter,null,queue,Context.RECEIVER_NOT_EXPORTED);
            else context.registerReceiver(receiver,filter,null,queue);
            listening=true;
            request.run();
        }catch(SecurityException denied){log.state=State.NO_PERMISSION;}
        catch(Exception error){log.state=State.FAILED;}
    }
    private final Runnable request=new Runnable(){
        @Override @SuppressLint("MissingPermission") public void run(){
            if(!open)return;
            try{
                long now=SystemClock.elapsedRealtime();
                if(ready()&&now>=nextRequest&&open){
                    nextRequest=now+GAP_MS;
                    log.requests++;
                    if(!manager.startScan())log.refused++;
                }
            }catch(SecurityException denied){log.state=State.NO_PERMISSION;}
            catch(RuntimeException unavailable){log.refused++;}
            if(open)queue.postDelayed(this,Math.max(1000L,nextRequest-SystemClock.elapsedRealtime()));
        }
    };

    private final BroadcastReceiver receiver=new BroadcastReceiver(){
        @Override @SuppressLint("MissingPermission") public void onReceive(Context c,Intent notice){
            if(!open||!WifiManager.SCAN_RESULTS_AVAILABLE_ACTION.equals(notice.getAction())
                    ||!notice.getBooleanExtra(WifiManager.EXTRA_RESULTS_UPDATED,false))return;
            try{
                if(!ready())return;
                List<ScanResult> rows=manager.getScanResults();
                long received=SystemClock.elapsedRealtimeNanos();
                if(!open||rows==null)return;
                log.results++;
                for(ScanResult row:rows){
                    if(!open)break;
                    if(row!=null)log.add(mac,row.timestamp,received,row.BSSID,row.level,row.frequency);
                }
                log.flush();
            }catch(SecurityException denied){log.state=State.NO_PERMISSION;}
            catch(IOException|RuntimeException unavailable){log.state=State.FAILED;open=false;}
        }
    };

    void pause(){open=false;}
    void stop(long duration,Runnable done){
        open=false;
        queue.removeCallbacks(request);
        queue.post(()->{
            if(listening)try{context.unregisterReceiver(receiver);}catch(RuntimeException ignored){}
            mac=null;
            try{log.finish(duration);}catch(IOException problem){log.state=State.FAILED;}
            finally{thread.quitSafely();done.run();}
        });
    }
}
