package kr.jihagil.recorder;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.*;
import android.os.*;
import android.text.*;
import android.text.method.LinkMovementMethod;
import android.util.TypedValue;
import android.view.*;
import android.widget.*;
import com.google.ar.core.ArCoreApk;
import java.io.*;
import java.util.*;

public final class WalkActivity extends Activity {
    private static final int INK=0xff103939, TEAL=0xff007968, MUTE=0xff506e70,
            PALE=0xffe0edeb, CREAM=0xfff3f8f7, RED=0xffbe403c;
    private static final int IDLE=0,WAIT=1,RUN=2,SAVE=3;
    private final Handler main=new Handler(Looper.getMainLooper());
    private int mode=IDLE;
    private boolean resumed,installing,permissionPending,interrupted,sensorsDone,arDone,hasPose;
    private long start,stopOffset;
    private String arResult="";
    private Context app;
    private ArCapture ar;
    private WalkSensors sensors;
    private WalkLog log;
    private Button begin,end;
    private TextView timer,badge,detail,status,notice;
    private RouteMark icon;

    private int dp(int size){return Math.round(size*getResources().getDisplayMetrics().density);}
    private GradientDrawable bg(int color,int radius){
        GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;
    }
    private LinearLayout area(){
        LinearLayout box=new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);box.setGravity(Gravity.CENTER_HORIZONTAL);
        return box;
    }
    private void add(LinearLayout box, View v, int h,int top){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,h<0?h:dp(h));lp.topMargin=dp(top);box.addView(v,lp);
    }
    private TextView text(LinearLayout box,String s,int size,int color,boolean bold,int top){
        TextView t=new TextView(this); t.setText(s);t.setGravity(Gravity.CENTER);
        t.setTextColor(color);t.setTextSize(TypedValue.COMPLEX_UNIT_SP,size);
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setLineSpacing(dp(2),1);t.setBreakStrategy(Layout.BREAK_STRATEGY_HIGH_QUALITY);
        add(box,t,-2,top);return t;
    }
    private Button button(LinearLayout box,String s){
        Button b=new Button(this);b.setText(s);b.setTextSize(20);b.setAllCaps(false);
        b.setPadding(dp(8),dp(15),dp(8),dp(15));b.setMinHeight(dp(64));
        b.setTypeface(Typeface.DEFAULT_BOLD);b.setStateListAnimator(null);add(box,b,-2,12);return b;
    }
    private void look(Button b,boolean enabled,int color){
        b.setEnabled(enabled);b.setTextColor(enabled?Color.WHITE:0xff637b7a);
        b.setBackground(new RippleDrawable(android.content.res.ColorStateList.valueOf(0x33ffffff),
                bg(enabled?color:PALE,19),null));
    }
    private void layout(){
        ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setBackgroundColor(CREAM);
        scroll.setOnApplyWindowInsetsListener((v,w)->{
            v.setPadding(w.getSystemWindowInsetLeft(),w.getSystemWindowInsetTop(),
                    w.getSystemWindowInsetRight(),w.getSystemWindowInsetBottom());return w;
        });
        LinearLayout box=area();box.setPadding(dp(22),dp(18),dp(22),dp(18));box.setGravity(Gravity.CENTER);
        scroll.addView(box,new ScrollView.LayoutParams(-1,-2));
        text(box,"지하길",21,TEAL,true,0);
        LinearLayout card=area();card.setBackground(bg(Color.WHITE,30));card.setPadding(dp(12),dp(24),dp(12),dp(21));
        add(box,card,-2,22);
        icon=new RouteMark(this);add(card,icon,72,0);
        badge=text(card,"기록 준비",16,TEAL,true,13);
        timer=text(card,"00:00",47,INK,true,2);timer.setFontFeatureSettings("tnum");
        timer.setSingleLine();timer.setAutoSizeTextTypeUniformWithConfiguration(25,47,1,TypedValue.COMPLEX_UNIT_SP);
        timer.setHeight(dp(69));
        status=text(card,"후면 카메라를 가리지 말고\n주변이 보이게 들어 주세요.",16,MUTE,false,8);
        status.setMinLines(2);status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        detail=text(box,"화면을 켜 둔 채 걸어 주세요.\n화면을 끄거나 앱을 바꾸면 저장돼요.",15,INK,false,18);
        detail.setMinLines(2);
        begin=button(box,"데이터 모으기");end=button(box,"데이터 모으기 종료");
        begin.setOnClickListener(v->prepare());end.setOnClickListener(v->finishWalk(false));
        notice=text(box,"센서와 허용한 위치를 기기에 저장해요.\n카메라 영상과 소리는 저장하지 않아요.",13,MUTE,false,17);
        TextView legal=text(box,"",12,MUTE,false,9);
        legal.setText(Html.fromHtml("3D 추적에 Google의 <a href=\"https://play.google.com/store/apps/details?id=com.google.ar.core\">Google Play AR 서비스</a>를 사용해요. <a href=\"https://policies.google.com/privacy\">Google 개인정보처리방침</a>이 적용돼요.",Html.FROM_HTML_MODE_LEGACY));
        legal.setLinkTextColor(TEAL);legal.setMovementMethod(LinkMovementMethod.getInstance());
        setContentView(scroll);state(IDLE);
    }
    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);app=getApplicationContext();
        getWindow().setStatusBarColor(CREAM);getWindow().setNavigationBarColor(CREAM);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR|View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        layout();look(begin,false,TEAL);
        new Thread(()->{
            int n=WalkStore.recover(app);
            main.post(()->{
                if(mode==IDLE){
                    look(begin,true,TEAL);
                    if(n!=0)detail.setText(n<0?"저장 공간을 확인하고 다시 열어 주세요.":"중단된 기록 "+n+"개를 다운로드에 복구했어요.");
                }
            });
        },"Walk-Recover").start();
    }
    private void state(int m){
        mode=m;look(begin,m==IDLE,TEAL);look(end,m==RUN,RED);
        if(m==RUN||m==SAVE)getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private boolean granted(String p){return checkSelfPermission(p)==PackageManager.PERMISSION_GRANTED;}
    private void prepare(){
        if(mode!=IDLE)return;
        state(WAIT);badge.setText("준비 중");status.setText("카메라와 위치 권한을 확인하고 있어요.");
        ArrayList<String> ask=new ArrayList<>();
        if(!granted(Manifest.permission.CAMERA))ask.add(Manifest.permission.CAMERA);
        if(!granted(Manifest.permission.ACCESS_COARSE_LOCATION)){
            ask.add(Manifest.permission.ACCESS_COARSE_LOCATION);ask.add(Manifest.permission.ACCESS_FINE_LOCATION);
        }
        if(Build.VERSION.SDK_INT<29&&!granted(Manifest.permission.WRITE_EXTERNAL_STORAGE))ask.add(Manifest.permission.WRITE_EXTERNAL_STORAGE);
        if(!ask.isEmpty()){permissionPending=true;requestPermissions(ask.toArray(new String[0]),77);}
        else ready();
    }
    @Override public void onRequestPermissionsResult(int n,String[] p,int[] r){
        super.onRequestPermissionsResult(n,p,r);
        if(n==77&&mode==WAIT){permissionPending=false;if(resumed)ready();}
    }
    @Override public void onResume(){
        super.onResume();resumed=true;
        if(mode==WAIT&&!permissionPending)ready();
    }
    @Override public void onPause(){
        resumed=false;if(mode==RUN)finishWalk(true);super.onPause();
    }
    private void blocked(String s){installing=false;state(IDLE);badge.setText("준비 필요");status.setText(s);}
    private void ready(){
        if(!resumed||mode!=WAIT)return;
        if(Build.VERSION.SDK_INT<29&&!granted(Manifest.permission.WRITE_EXTERNAL_STORAGE)){
            blocked("다운로드에 저장하려면\n저장 공간 권한이 필요해요.");return;
        }
        boolean attempt=granted(Manifest.permission.CAMERA);
        String reason=attempt?"UNAVAILABLE":"NO_CAMERA_PERMISSION";
        if(attempt)try{
            ArCoreApk apk=ArCoreApk.getInstance();
            if(apk.checkAvailability(this).isUnsupported())attempt=false;
            else if(apk.requestInstall(this,!installing)==ArCoreApk.InstallStatus.INSTALL_REQUESTED){
                installing=true;status.setText("Google Play AR 서비스를 준비하고 있어요.");return;
            }
        }catch(Exception|LinkageError ex){attempt=false;reason=ex.getClass().getSimpleName();}
        installing=false;
        if(getNoBackupFilesDir().getUsableSpace()<32L*1024*1024){
            blocked("저장 공간을 확보한 다음 다시 시도해 주세요.");return;
        }
        try{
            log=new WalkLog(WalkStore.root(app));WalkStore.active.add(log.id);
            log.synthetic="ranchu".equals(Build.HARDWARE)||"goldfish".equals(Build.HARDWARE);
        }catch(IOException|RuntimeException ex){blocked("저장 공간을 확인해 주세요.");return;}
        start=SystemClock.elapsedRealtimeNanos();
        state(RUN);interrupted=false;hasPose=false;arDone=!attempt;sensorsDone=false;
        arResult=attempt?"INITIALIZING":reason;
        sensors=new WalkSensors(app,log,start,()->main.post(()->finishWalk(true)));
        sensors.begin(granted(Manifest.permission.ACCESS_COARSE_LOCATION),granted(Manifest.permission.ACCESS_FINE_LOCATION));
        ar=null;
        if(attempt){
            ar=new ArCapture(app,log.dir,start,new ArCapture.Listener(){
                public void onStatus(String s,String why){
                    if(mode!=RUN)return;
                    if("tracking".equals(s)){
                        hasPose=true;arResult="TRACKING";icon.tracking(true);badge.setText("기록 중");
                        status.setText("3D 경로를 기록하고 있어요.\n그대로 걸어 주세요.");
                    }else{
                        arResult="PAUSED_"+why;
                        icon.tracking(false);badge.setText("센서 기록 중");
                        if("INSUFFICIENT_LIGHT".equals(why))status.setText("주변이 어두워요.\n카메라가 가려졌는지 확인해 주세요.");
                        else status.setText("3D 위치를 찾고 있어요.\n주변이 보이게 들어 주세요.");
                    }
                }
                public void onFinished(String error){
                    arDone=true;if(!error.isEmpty())arResult=error;
                    if(mode==RUN)onlySensors();
                    else if(mode==SAVE)publishWhenClosed();
                }
            });
            badge.setText("센서 기록 중");status.setText("3D 위치를 찾고 있어요.\n주변이 보이게 들어 주세요.");
            ar.start();
        }else onlySensors();
        tick.run();
    }
    private void onlySensors(){
        icon.tracking(false);badge.setText("센서만 기록 중");
        status.setText("NO_CAMERA_PERMISSION".equals(arResult)?"3D 기록을 하려면 설정에서\n카메라를 허용해 주세요.":"3D 추적을 사용할 수 없어요.\nAR 지원과 카메라 상태를 확인해 주세요.");
    }
    private final Runnable tick=new Runnable(){
        public void run(){
            if(mode!=RUN)return;
            long sec=(SystemClock.elapsedRealtimeNanos()-start)/1000000000L;
            timer.setText(String.format(Locale.ROOT,"%02d:%02d",sec/60,sec%60));
            if(sec>3&&(!log.acceleration||!log.gyro))detail.setText("움직임 센서 일부가 감지되지 않아요.");
            else detail.setText("화면을 켜 둔 채 걸어 주세요.\n종료하면 다운로드에 저장돼요.");
            if(sec%10==0&&getNoBackupFilesDir().getUsableSpace()<16L*1024*1024){finishWalk(true);return;}
            main.postDelayed(this,500);
        }
    };
    private void finishWalk(boolean background){
        if(mode!=RUN)return;
        stopOffset=SystemClock.elapsedRealtimeNanos()-start;
        state(SAVE);interrupted=background;main.removeCallbacks(tick);icon.tracking(false);
        badge.setText("저장 중");status.setText("기록을 정리하고 있어요.");detail.setText("");
        if(ar!=null)ar.stop();
        sensors.end(()->main.post(()->{sensorsDone=true;publishWhenClosed();}));
    }
    private void publishWhenClosed(){
        if(!arDone||!sensorsDone||mode!=SAVE)return;
        final long duration=Math.max(Math.max(stopOffset,log.lastReceipt),ar==null?0:ar.lastReceipt);
        final String result=sensors.failed?"error":interrupted?"interrupted":"complete";
        new Thread(()->{
            String filename=null;
            try{
                log.meta(duration,result,arResult);
                filename=WalkStore.publish(app,log.dir);
            }catch(IOException|RuntimeException ignored){}finally{WalkStore.active.remove(log.id);}
            final String saved=filename;
            main.post(()->{
                state(IDLE);badge.setText(saved==null?"저장 보류":"저장 완료");
                if(saved!=null){
                    status.setText("다운로드  ›  Jihagil\n"+saved);
                    detail.setText(sensors.failed?"기록 오류 전까지 저장했어요.":interrupted?"화면을 벗어나 자동으로 저장했어요.":!hasPose?"3D 위치 없이 센서 기록을 저장했어요.":"다음 구간도 바로 기록할 수 있어요.");
                }else{
                    status.setText("기기에 임시 보관했어요.\n저장 공간을 확인해 주세요.");
                    detail.setText("앱을 다시 열면 저장을 재시도해요.");
                }
            });
        },"Walk-Publish").start();
    }
    @Override public boolean onKeyDown(int code,KeyEvent e){
        if(mode==RUN&&code==KeyEvent.KEYCODE_VOLUME_DOWN){if(e.getRepeatCount()==0)sensors.mark();return true;}
        return super.onKeyDown(code,e);
    }
    @Override public boolean onKeyUp(int code,KeyEvent e){
        if(mode==RUN&&code==KeyEvent.KEYCODE_VOLUME_DOWN)return true;
        return super.onKeyUp(code,e);
    }
    private static final class RouteMark extends View {
        private boolean live;
        RouteMark(Context c){super(c);}
        void tracking(boolean on){live=on;invalidate();}
        @Override protected void onDraw(Canvas c){
            Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);c.translate(getWidth()/2f,getHeight()/2f);c.scale(getHeight()/72f,getHeight()/72f);
            p.setColor(0xffdef5ed);c.drawCircle(0,0,36,p);
            p.setColor(TEAL);p.setStyle(Paint.Style.STROKE);p.setStrokeWidth(3.5f);
            Path path=new Path();path.moveTo(-14,13);path.lineTo(-7,13);path.cubicTo(8,13,-11,-12,9,-12);
            c.drawPath(path,p);c.drawCircle(-16,13,4,p);
            p.setStyle(Paint.Style.FILL);c.drawCircle(13,-12,live?9:7,p);
            p.setColor(Color.WHITE);c.drawCircle(13,-12,3,p);
        }
    }
}
