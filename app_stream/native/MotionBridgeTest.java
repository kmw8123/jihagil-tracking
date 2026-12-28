package kr.stationguide.walk;

import android.app.*;
import android.os.*;
import android.hardware.*;
import android.webkit.WebView;
import org.json.JSONObject;

/** Test the actual bridge callbacks against the tiny in-memory doubles in host_test.py. */
public final class MotionBridgeTest implements MotionBridge.Journey {
    int token=1,checks;
    boolean allowed=true;
    final Handler handler=new Handler();
    final Activity app=new Activity();
    final WebView web=new WebView();
    final MotionBridge bridge=new MotionBridge(app,handler,web,this);
    public boolean current(int key){return token==key;}
    public boolean ready(int key){return current(key)&&allowed;}
    void check(boolean value){
        checks++;
        if(!value)throw new AssertionError("bridge check "+checks);
    }
    String last(){return web.sent.get(web.sent.size()-1);}
    boolean stopped(){return handler.pending==null&&app.sensors.active==null;}
    void allow(){
        bridge.start(token);
        check(stopped());
        AlertDialog.last.yes.onClick(AlertDialog.last,1);
    }
    void tick(){
        SystemClock.now+=100000000;
        handler.pending.run();
    }
    void run() throws Exception {
        SystemClock.now=3000000000L;
        allowed=false;
        bridge.start(999);
        check(web.sent.isEmpty());
        bridge.start(token);
        check(last().contains("kind=unavailable")&&stopped()&&AlertDialog.last==null);
        allowed=true;
        token++;
        bridge.start(token);
        AlertDialog.last.no.onClick(AlertDialog.last,0);
        check(last().contains("kind=unavailable")&&stopped());
        int count=web.sent.size();
        bridge.start(token);
        check(web.sent.size()==count&&stopped());
        token++;
        bridge.start(token);
        AlertDialog oldDialog=AlertDialog.last;
        bridge.end();
        oldDialog.yes.onClick(oldDialog,1);
        check(stopped()&&last().contains("kind=unavailable"));

        token++;
        app.sensors.failed=4; // gyro registration after successful accelerometer
        allow();
        check(stopped()&&last().contains("kind=unavailable"));
        token++;
        app.sensors.failed=6; // optional pressure
        allow();
        check(last().contains("kind=start")&&last().contains("baro=false"));
        SensorEventListener old=app.sensors.active;
        Runnable staleTick=handler.pending;
        JSONObject fix=new JSONObject();
        bridge.attach(fix,SystemClock.now-1,SystemClock.now);
        check(fix.values.isEmpty());
        bridge.attach(fix,SystemClock.now+2,SystemClock.now+4);
        check(fix.values.get("motionNs").equals(2L)&&fix.values.get("receivedNs").equals(4L));
        tick();
        check(last().contains("kind=batch")&&last().contains("rows=[]"));
        bridge.stop(token-1);
        check(old==app.sensors.active);
        bridge.stop(token);
        check(stopped()&&last().contains("kind=stop"));

        token++;
        app.sensors.failed=-1;
        allow();
        check(last().contains("baro=true"));
        SensorEvent e=new SensorEvent();
        e.sensor=new Sensor(6);
        e.timestamp=SystemClock.now+100;
        e.values=new float[]{1000};
        SystemClock.now+=110;
        count=web.sent.size();
        old.onSensorChanged(e);
        staleTick.run();
        check(web.sent.size()==count&&app.sensors.active!=old);
        tick();
        check(last().contains("rows=[]"));
        e.timestamp=SystemClock.now;
        // An event delivered at the sealed boundary must not enter the next batch.
        app.sensors.active.onSensorChanged(e);
        tick();
        check(last().contains("rows=[]"));
        e.timestamp=SystemClock.now;
        SystemClock.now++;
        app.sensors.active.onSensorChanged(e);
        tick();
        check(last().contains("baro, [100000.0]")&&last().contains("token="+token));
        allowed=false;
        tick();
        check(stopped()&&last().contains("kind=stop"));
        JSONObject ignored=new JSONObject();
        bridge.attach(ignored,SystemClock.now,SystemClock.now);
        check(ignored.values.isEmpty());
        token++;
        allowed=true;
        web.delayed=true;
        allow();
        tick();tick();tick();tick();
        check(stopped()&&last().contains("kind=stop"));
        System.out.println("MotionBridge lifecycle assertions passed: "+checks);
    }
    public static void main(String[] args) throws Exception {new MotionBridgeTest().run();}
}
