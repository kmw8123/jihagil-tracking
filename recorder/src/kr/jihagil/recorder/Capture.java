package kr.jihagil.recorder;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.Context;
import android.content.pm.PackageManager;
import android.hardware.*;
import android.location.*;
import android.os.*;
import java.io.IOException;

import static kr.jihagil.recorder.SessionLog.*;

/** All sensor callbacks, log writes and finalization share a single queue. */
final class Capture implements SensorEventListener, LocationListener {
    private final SensorManager sensors;
    private final LocationManager location;
    final Handler queue;
    final SessionLog log;
    private final Runnable error;
    volatile boolean open,failed;
    long origin;
    WifiCapture wifi;
    boolean wifiUnavailable;
    Capture(Context context,Handler queue,SessionLog log,Runnable error){
        sensors=context.getSystemService(SensorManager.class);
        location=context.getSystemService(LocationManager.class);
        this.queue=queue;this.log=log;this.error=error;
    }
    long now(){return SystemClock.elapsedRealtimeNanos()-origin;}

    @SuppressLint("MissingPermission")
    void start(Context context,boolean recordGps,boolean recordWifi){
        origin=SystemClock.elapsedRealtimeNanos();
        open=true;
        listen(ACC,Sensor.TYPE_ACCELEROMETER);
        listen(GYRO,Sensor.TYPE_GYROSCOPE);
        listen(BARO,Sensor.TYPE_PRESSURE);
        if(log.rotationEnabled)listen(ROT,Sensor.TYPE_ROTATION_VECTOR);
        if(log.magneticEnabled)listen(MAG,Sensor.TYPE_MAGNETIC_FIELD);
        if(recordWifi)try{wifi=new WifiCapture(context,log,origin);}
        catch(IOException|RuntimeException trouble){wifiUnavailable=true;}
        Stats g=log.stats[GPS];
        try{
            if(!recordGps)g.state=State.DISABLED;
            else if(context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)!=PackageManager.PERMISSION_GRANTED)
                g.state=State.NO_PERMISSION;
            else if(location==null||!location.getAllProviders().contains(LocationManager.GPS_PROVIDER))
                g.state=State.ABSENT;
            else if(!location.isProviderEnabled(LocationManager.GPS_PROVIDER))
                g.state=State.DISABLED;
            else location.requestLocationUpdates(LocationManager.GPS_PROVIDER,1000L,0f,this,queue.getLooper());
        }catch(SecurityException denied){g.state=State.NO_PERMISSION;}
        catch(RuntimeException unavailable){g.state=State.FAILED;}
    }

    private void listen(int channel,int type){
        Stats s=log.stats[channel];
        try{
            Sensor sensor=sensors==null?null:sensors.getDefaultSensor(type);
            if(sensor==null)s.state=State.ABSENT;
            else if(!sensors.registerListener(this,sensor,channel==BARO?100000:20000,0,queue))
                s.state=State.FAILED;
        }catch(RuntimeException unavailable){s.state=State.FAILED;}
    }

    @Override public void onSensorChanged(SensorEvent e){
        if(!open||failed)return;
        long recv=now(),t=e.timestamp-origin;
        float[] v=e.values;
        try{
            switch(e.sensor.getType()){
                case Sensor.TYPE_ACCELEROMETER:
                    log.imu(ACC,t,recv,v[0],v[1],v[2],e.accuracy);break;
                case Sensor.TYPE_GYROSCOPE:
                    log.imu(GYRO,t,recv,v[0],v[1],v[2],e.accuracy);break;
                case Sensor.TYPE_PRESSURE:
                    log.pressure(t,recv,v[0],e.accuracy);break;
                case Sensor.TYPE_ROTATION_VECTOR:
                    log.rotation(t,recv,v,e.accuracy);break;
                case Sensor.TYPE_MAGNETIC_FIELD:
                    log.magnetic(t,recv,v,e.accuracy);break;
            }
        }catch(IOException problem){fail();}
    }
    @Override public void onAccuracyChanged(Sensor sensor,int accuracy){}

    @Override public void onLocationChanged(Location loc){
        if(!open||failed)return;
        long recv=now();
        try{
            log.gps(loc.getElapsedRealtimeNanos()-origin,recv,loc.getLatitude(),loc.getLongitude(),
                loc.hasAccuracy()?loc.getAccuracy():Float.NaN);
        }catch(IOException problem){fail();}
    }
    @Override public void onProviderEnabled(String provider){
        if(open)log.stats[GPS].state=State.WAIT;
    }
    @Override public void onProviderDisabled(String provider){
        if(open)log.stats[GPS].state=State.DISABLED;
    }
    @Override public void onStatusChanged(String provider,int status,Bundle extra){}

    void point(long time,int id,int kind){
        if(open)queue.post(()->{
            try{if(!failed)log.point(time,id,kind);}
            catch(IOException problem){fail();}
        });
    }
    void mode(int carry,int motion){
        long time=now();
        if(open)queue.post(()->{
            try{if(!failed)log.mode(time,carry,motion);}
            catch(IOException problem){fail();}
        });
    }
    private void fail(){
        if(!failed){failed=true;error.run();}
    }
    void stop(boolean background,Runnable done){
        if(!open)return;
        open=false;
        if(wifi!=null)wifi.pause();
        final long end=now();
        if(sensors!=null)sensors.unregisterListener(this);
        if(location!=null)try{location.removeUpdates(this);}catch(RuntimeException ignored){}
        Runnable finish=()->queue.post(()->{
            try{log.finish(end,background,failed);}
            catch(IOException problem){failed=true;}
            done.run();
        });
        if(wifi==null)finish.run();else wifi.stop(end,finish);
    }
}
