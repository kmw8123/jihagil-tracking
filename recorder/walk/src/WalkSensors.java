package kr.jihagil.recorder;

import android.annotation.SuppressLint;
import android.content.*;
import android.hardware.*;
import android.location.*;
import android.net.wifi.*;
import android.os.*;
import java.io.*;
import java.util.*;

/** Event measurements and delivery times share the elapsedRealtime origin with AR. */
final class WalkSensors implements SensorEventListener,LocationListener {
    private final SensorManager sensors;
    private final LocationManager location;
    private final WifiManager wifi;
    private final HandlerThread worker=new HandlerThread("Walk-IO");
    private final Handler queue;
    private final Runnable failure;
    private final long start;
    private final WalkLog log;
    volatile boolean failed;
    private boolean closed;
    WalkSensors(Context ctx,WalkLog log,long origin,Runnable error){
        sensors=ctx.getSystemService(SensorManager.class);
        location=ctx.getSystemService(LocationManager.class);
        wifi=ctx.getSystemService(WifiManager.class);
        this.log=log;start=origin;failure=error;
        worker.start();queue=new Handler(worker.getLooper());
    }
    long now(){return SystemClock.elapsedRealtimeNanos()-start;}

    @SuppressLint("MissingPermission")
    void begin(boolean allowLocation,boolean precise){
        for(int type:new int[]{Sensor.TYPE_ACCELEROMETER,Sensor.TYPE_GYROSCOPE,Sensor.TYPE_MAGNETIC_FIELD,Sensor.TYPE_PRESSURE}){
            try{
                Sensor sensor=sensors.getDefaultSensor(type);
                int period=(type==Sensor.TYPE_PRESSURE)?100000:(type==Sensor.TYPE_MAGNETIC_FIELD?40000:10000);
                if(sensor!=null)sensors.registerListener(this,sensor,period,0,queue);
            }catch(RuntimeException ignored){}
        }
        if(allowLocation && location!=null){
            for(String p:new String[]{"fused","gps","network"}){
                if(!precise&&"gps".equals(p))continue;
                try{
                    if(location.getAllProviders().contains(p))
                        location.requestLocationUpdates(p,1000L,0f,this,queue.getLooper());
                }catch(RuntimeException ignored){}
            }
        }
        if(precise&&wifi!=null)queue.post(summary);
    }
    private final Runnable summary=new Runnable(){
        @SuppressLint("MissingPermission")
        public void run(){
            if(closed||failed)return;
            try{
                List<ScanResult> rows=wifi.getScanResults();
                long r=now(), newest=-1;int a=0,b=0,c=0,best=-128;
                // No access point identifiers, no active Wi-Fi scanning.
                for(ScanResult row:rows){
                    long t=row.timestamp*1000L-start;
                    if(t<0||t>r||r-t>10000000000L||row.level>=0)continue;
                    if(row.frequency<3000)a++;else if(row.frequency<5925)b++;else c++;
                    best=Math.max(best,row.level);newest=Math.max(newest,t);
                }
                if(newest>=0)log.radio(newest,r,a,b,c,best);
            }catch(RuntimeException ignored){}catch(IOException e){fail();}
            queue.postDelayed(this,5000);
        }
    };
    void mark(){ long t=now(); queue.post(()->{
        if(!closed&&!failed)try{log.mark(t);}catch(IOException e){fail();}
    });}
    private void fail(){if(!failed){failed=true;failure.run();}}
    @Override public void onSensorChanged(SensorEvent e){
        if(closed||failed)return;
        float[] v=e.values;long t=e.timestamp-start,r=now();
        try{
            switch(e.sensor.getType()){
                case Sensor.TYPE_ACCELEROMETER:log.sensor("acc",t,r,v[0],v[1],v[2]);break;
                case Sensor.TYPE_GYROSCOPE:log.sensor("gyro",t,r,v[0],v[1],v[2]);break;
                case Sensor.TYPE_MAGNETIC_FIELD:log.sensor("mag",t,r,v[0],v[1],v[2]);break;
                case Sensor.TYPE_PRESSURE:log.sensor("baro",t,r,v[0],0,0);break;
            }
        }catch(IOException failure){fail();}
    }
    @Override public void onLocationChanged(Location loc){
        if(closed||failed||!loc.hasAccuracy())return;
        String p=loc.getProvider();
        if(!"gps".equals(p)&&!"network".equals(p)&&!"fused".equals(p))return;
        try{log.fix(p,loc.getElapsedRealtimeNanos()-start,now(),loc.getLatitude(),loc.getLongitude(),loc.getAccuracy());}
        catch(IOException e){fail();}
    }
    @Override public void onAccuracyChanged(Sensor s,int n){}
    @Override public void onProviderEnabled(String name){}
    @Override public void onProviderDisabled(String name){}
    @Override public void onStatusChanged(String provider,int status,Bundle b){}
    void end(Runnable done){
        if(sensors!=null)sensors.unregisterListener(this);
        if(location!=null)try{location.removeUpdates(this);}catch(RuntimeException ignored){}
        queue.removeCallbacks(summary);
        queue.post(()->{
            closed=true;
            try{log.close();}catch(IOException e){failed=true;}
            finally{worker.quitSafely();done.run();}
        });
    }
}
