"""Minimal JVM doubles. Execute the unchanged API-36-compiled MotionBridge bytecode."""
import os
from pathlib import Path

STUBS={
    "android.content.Context": """public class Context { public static final String SENSOR_SERVICE="sensor"; }""",
    "android.content.DialogInterface": """
public interface DialogInterface {
  interface OnClickListener {void onClick(DialogInterface d,int which);}
  interface OnCancelListener {void onCancel(DialogInterface d);}
}""",
    "android.app.Activity": """
public class Activity extends android.content.Context {
  public final android.hardware.SensorManager sensors=new android.hardware.SensorManager();
  public Object getSystemService(String key){return sensors;}
}""",
    "android.app.AlertDialog": """
import android.content.*;
public class AlertDialog implements DialogInterface {
  public static AlertDialog last;
  public OnClickListener yes,no;
  public void dismiss(){}
  public static class Builder {
    final AlertDialog d=new AlertDialog();
    public Builder(Context c){}
    public Builder setTitle(CharSequence s){return this;}
    public Builder setMessage(CharSequence s){return this;}
    public Builder setOnCancelListener(OnCancelListener l){return this;}
    public Builder setPositiveButton(CharSequence s,OnClickListener l){d.yes=l;return this;}
    public Builder setNegativeButton(CharSequence s,OnClickListener l){d.no=l;return this;}
    public AlertDialog show(){return last=d;}
  }
}""",
    "android.hardware.Sensor": """
public class Sensor {
  public final int type;
  public Sensor(int t){type=t;}
  public int getType(){return type;}
}""",
    "android.hardware.SensorEvent": """
public class SensorEvent {
  public Sensor sensor;
  public long timestamp;
  public float[] values;
}""",
    "android.hardware.SensorEventListener": """
public interface SensorEventListener {
  void onSensorChanged(SensorEvent e);
  void onAccuracyChanged(Sensor s,int accuracy);
}""",
    "android.hardware.SensorManager": """
public class SensorManager {
  public SensorEventListener active;
  public int failed=-1;
  public Sensor getDefaultSensor(int type){return new Sensor(type);}
  public boolean registerListener(SensorEventListener listener,Sensor sensor,int us,int latency,android.os.Handler h){
    if(sensor.type==failed)return false;
    active=listener;return true;
  }
  public void unregisterListener(SensorEventListener listener){if(active==listener)active=null;}
}""",
    "android.os.Handler": """
public class Handler {
  public Runnable pending;
  public boolean post(Runnable action){action.run();return true;}
  public boolean postDelayed(Runnable action,long ms){
    if(ms!=100)throw new AssertionError();
    pending=action;return true;
  }
  public void removeCallbacks(Runnable action){if(action==pending)pending=null;}
}""",
    "android.os.SystemClock": """
public final class SystemClock {
  public static long now;
  public static long elapsedRealtimeNanos(){return now;}
}""",
    "android.webkit.ValueCallback": "public interface ValueCallback<T> { void onReceiveValue(T value); }",
    "android.webkit.WebView": """
public class WebView {
  public final java.util.List<String> sent=new java.util.ArrayList<>();
  public boolean delayed;
  public void evaluateJavascript(String script,ValueCallback<String> done){
    sent.add(script);
    if(!delayed)done.onReceiveValue("true");
  }
}""",
    "org.json.JSONException": "public class JSONException extends Exception {}",
    "org.json.JSONObject": """
public class JSONObject {
  public final java.util.Map<String,Object> values=new java.util.LinkedHashMap<>();
  public JSONObject put(String key,Object value){values.put(key,value);return this;}
  public JSONObject put(String key,int value){return put(key,(Object)value);}
  public JSONObject put(String key,long value){return put(key,(Object)value);}
  public JSONObject put(String key,boolean value){return put(key,(Object)value);}
  public String toString(){return values.toString();}
}""",
    "org.json.JSONArray": """
public class JSONArray {
  final java.util.List<Object> values=new java.util.ArrayList<>();
  public JSONArray put(Object v){values.add(v);return this;}
  public JSONArray put(long v){return put((Object)v);}
  public JSONArray put(double v){return put((Object)v);}
  public String toString(){return values.toString();}
}""",
}


def test_bridge(root,classes,run,options):
    mock=root/'test-doubles'
    mock.mkdir()
    paths=[]
    for dotted,body in STUBS.items():
        package,name=dotted.rsplit('.',1)
        path=mock/(name+'.java')
        path.write_text('package '+package+';\n'+body+'\n',encoding='utf8')
        paths.append(path)
    cp=os.pathsep.join(map(str,[mock,classes]))
    test=Path(__file__).resolve().with_name('MotionBridgeTest.java')
    run('javac',*options,'-classpath',cp,'-d',mock,*paths,test)
    run('java','-cp',cp,'kr.stationguide.walk.MotionBridgeTest')
