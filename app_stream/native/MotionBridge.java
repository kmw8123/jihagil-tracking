package kr.stationguide.walk;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Handler;
import android.os.SystemClock;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Opt-in foreground-only interface for an isolated copy of StationActivity. */
public final class MotionBridge {
    interface Journey {
        boolean current(int token);
        boolean ready(int token);
    }

    private final Activity activity;
    private final Handler main;
    private final WebView web;
    private final Journey journey;
    private final SensorManager manager;
    private int attempted;
    private Run current;

    MotionBridge(Activity activity,Handler main,WebView web,Journey journey) {
        this.activity=activity;
        this.main=main;
        this.web=web;
        this.journey=journey;
        manager=(SensorManager)activity.getSystemService(Context.SENSOR_SERVICE);
    }

    @JavascriptInterface public void start(final int token) {
        main.post(()->{
            if(token<=0||attempted==token||!journey.current(token))return;
            end();
            attempted=token;
            Run next=new Run(token);
            current=next;
            if(!ready(token)||manager==null){next.finish();return;}
            try {
                next.prompt=new AlertDialog.Builder(activity)
                    .setTitle("이 보행에서만 센서 추적 시험")
                    .setMessage("길안내 중 가속도·회전·기압과 현재 위치를 기기에서 함께 처리합니다. "
                        +"센서 기록을 파일에 저장하거나 외부로 보내지 않습니다. "
                        +"화면을 벗어나거나 길안내를 종료하면 센서 수집을 중단합니다. "
                        +"거절해도 기존 위치 안내를 계속 이용할 수 있습니다.")
                    .setNegativeButton("사용 안 함",(dialog,which)->next.finish())
                    .setPositiveButton("이번만 허용",(dialog,which)->next.begin())
                    .setOnCancelListener(dialog->next.finish())
                    .show();
            } catch(RuntimeException ex) {
                next.finish();
            }
        });
    }

    @JavascriptInterface public void stop(final int token) {
        main.post(()->{if(current!=null&&current.token==token)end();});
    }

    // Called directly on the UI thread before pausing or replacing the GPS journey.
    void end() {
        if(current!=null)current.finish();
    }

    private boolean ready(int token) {
        try {
            return journey.ready(token);
        } catch(RuntimeException denied) {
            return false;
        }
    }

    void attach(JSONObject payload,long measured,long received) throws JSONException {
        Run run=current;
        if(run==null||!run.started||!ready(run.token))return;
        long[] ns=run.clock.fix(measured,received);
        if(ns!=null)payload.put("motionNs",ns[0]).put("receivedNs",ns[1]);
    }

    private final class Run implements SensorEventListener,Runnable {
        final int token;
        MotionClock clock;
        AlertDialog prompt;
        boolean baro,started;
        int pending;
        Run(int token){this.token=token;}

        boolean listen(int type,int periodUs) {
            Sensor sensor=manager.getDefaultSensor(type);
            return sensor!=null&&manager.registerListener(this,sensor,periodUs,0,main);
        }

        void begin() {
            if(this!=current||started)return;
            prompt=null;
            try {
                if(!ready(token)
                    ||!listen(Sensor.TYPE_ACCELEROMETER,25000)
                    ||!listen(Sensor.TYPE_GYROSCOPE,25000)
                    ||!listen(Sensor.TYPE_ROTATION_VECTOR,25000)) {
                    finish();
                    return;
                }
                try {
                    baro=listen(Sensor.TYPE_PRESSURE,100000);
                } catch(SecurityException ignored) {
                    baro=false;
                }
                clock=new MotionClock(SystemClock.elapsedRealtimeNanos());
                started=dispatch("start",new JSONObject().put("baro",baro));
                if(!started||!main.postDelayed(this,100))finish();
            } catch(JSONException|RuntimeException ex) {
                finish();
            }
        }

        @Override public void onSensorChanged(SensorEvent event) {
            if(this!=current||!started)return;
            long recv=SystemClock.elapsedRealtimeNanos();
            int id;
            switch(event.sensor.getType()) {
                case Sensor.TYPE_ACCELEROMETER:id=MotionClock.ACC;break;
                case Sensor.TYPE_GYROSCOPE:id=MotionClock.GYRO;break;
                case Sensor.TYPE_ROTATION_VECTOR:id=MotionClock.ROTATION;break;
                case Sensor.TYPE_PRESSURE:if(!baro)return;id=MotionClock.BARO;break;
                default:return;
            }
            try {
                clock.add(id,event.timestamp,recv,event.values);
            } catch(RuntimeException ex) {
                finish();
            }
        }
        @Override public void onAccuracyChanged(Sensor sensor,int accuracy){}

        @Override public void run() {
            if(this!=current||!started)return;
            try {
                if(!ready(token)||pending>=4){finish();return;}
                MotionClock.Batch batch=clock.take(SystemClock.elapsedRealtimeNanos());
                JSONArray rows=new JSONArray();
                for(MotionClock.Row row:batch.rows) {
                    JSONArray values=new JSONArray();
                    for(float v:row.data)values.put((double)v);
                    rows.put(new JSONArray().put(row.t).put(row.recv).put(row.channel).put(values));
                }
                if(!dispatch("batch",new JSONObject().put("untilNs",batch.untilNs).put("rows",rows))
                        ||!main.postDelayed(this,100))finish();
            } catch(JSONException|RuntimeException ex) {
                finish();
            }
        }

        boolean dispatch(String kind,JSONObject payload) {
            if(!journey.current(token))return false;
            try {
                payload.put("token",token).put("kind",kind);
                pending++;
                web.evaluateJavascript("window.dispatchEvent(new CustomEvent('station-motion',{detail:"
                    +payload+"}));",value->pending--);
                return true;
            } catch(JSONException|RuntimeException ex) {
                return false;
            }
        }

        void finish() {
            if(this!=current)return;
            current=null;
            main.removeCallbacks(this);
            if(clock!=null)clock.close();
            if(manager!=null)manager.unregisterListener(this);
            if(prompt!=null){prompt.dismiss();prompt=null;}
            dispatch(started?"stop":"unavailable",new JSONObject());
            started=false;
        }
    }
}
