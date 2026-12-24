package kr.jihagil.recorder;

import android.Manifest;
import android.app.*;
import android.content.Intent;
import android.content.ActivityNotFoundException;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.hardware.*;
import android.net.Uri;
import android.os.*;
import android.text.*;
import android.view.*;
import android.widget.*;
import org.json.JSONObject;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Locale;

import static kr.jihagil.recorder.SessionLog.*;

public final class RecorderActivity extends Activity {
    private static final int INK=0xff123149, TEAL=0xff006f60, MUTED=0xff496078;
    private static final int BG=0xffedf5f6, SNOW=Color.WHITE, RED=0xffa83530;
    private static final int ASK=407, SAVE=408, ASK_WIFI=409, SAVE_WIFI=410;
    private static final String[] CARRY_KO={"손에 들기","주머니","기타"};
    private static final String[] MOTION_KO={"걷기","뛰기","정지","계단","에스컬레이터","엘리베이터","기타"};
    private static final String[] KIND_KO={"일반 지점","출입구","개찰구","층간 진입","층간 도착","승강장","갈림길"};
    private static final int[] CHANNELS={ACC,GYRO,BARO,GPS,ROT,MAG};
    private static final String[] CHANNEL_KO={"가속도","자이로","기압","GPS","","","회전벡터","자기장"};
    private static final HandlerThread writer = new HandlerThread("JihagilSensorWriter");
    static {writer.start();}
    private final Handler worker=new Handler(writer.getLooper());
    private final Handler main=new Handler(Looper.getMainLooper());
    private Capture capture;
    private boolean busy, foreground, locked, downKeyHeld;
    private File dir;
    private TextView headline,timer,info,quality,pointStatus;
    private Spinner carry,motion,kind;
    private CheckBox gps,rotation,magnetic,auto,wifi;
    private boolean pendingWifi;
    private Button exportWifi;
    private EditText point;
    private Button go,stop,marker,protect,export,discard;
    private LinearLayout config,live,complete,controls;
    private int marked,lastId,modeCarry,modeMotion;
    private long lastClick=-1000000000L;
    private String savedId;

    int px(int d){return Math.round(d*getResources().getDisplayMetrics().density);}
    GradientDrawable rounded(int color,int radius){
        GradientDrawable d=new GradientDrawable();
        d.setColor(color);d.setCornerRadius(px(radius));return d;
    }
    <T extends View>T add(LinearLayout parent,T view,int height,int top){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,height>0?px(height):height);
        lp.topMargin=px(top);parent.addView(view,lp);return view;
    }
    LinearLayout box(LinearLayout parent){
        LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);
        l.setBackground(rounded(SNOW,20));l.setPadding(px(18),px(16),px(18),px(18));
        return add(parent,l,-2,12);
    }
    TextView text(LinearLayout parent,String s,int sp,int color,boolean bold,int gap){
        TextView t=new TextView(this);t.setText(s);t.setTextColor(color);
        t.setTextSize(sp);t.setLineSpacing(px(2),1);t.setIncludeFontPadding(false);
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
        return add(parent,t,-2,gap);
    }
    Button button(LinearLayout parent,String s,int fill,int color,View.OnClickListener click){
        Button b=new Button(this);
        b.setText(s);b.setTextSize(17);b.setSingleLine(false);b.setAllCaps(false);
        b.setMinHeight(px(54));b.setPadding(px(10),px(12),px(10),px(12));
        b.setBackground(rounded(fill,14));b.setTextColor(color);b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setOnClickListener(click);return add(parent,b,-2,10);
    }
    Spinner picker(LinearLayout parent,String name,String[] choices){
        text(parent,name,14,MUTED,true,10);
        Spinner spinner=new Spinner(this);
        ArrayAdapter<String> adapter=new ArrayAdapter<>(this,android.R.layout.simple_spinner_item,choices);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        spinner.setAdapter(adapter);spinner.setContentDescription(name);
        spinner.setMinimumHeight(px(52));
        return add(parent,spinner,-2,1);
    }
    CheckBox option(LinearLayout parent,String s){
        CheckBox b=new CheckBox(this);b.setText(s);b.setTextColor(INK);b.setTextSize(15);
        b.setMinHeight(px(48));return add(parent,b,-2,4);
    }
    @Override protected void onCreate(Bundle b){
        super.onCreate(b);
        dir=new File(getNoBackupFilesDir(),"walk");
        ScrollView sv=new ScrollView(this);sv.setBackgroundColor(BG);
        if(Build.VERSION.SDK_INT>=30)sv.setOnApplyWindowInsetsListener((v,insets)->{
            Insets bar=insets.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout()|WindowInsets.Type.ime());
            v.setPadding(bar.left,bar.top,bar.right,bar.bottom);return insets;
        });
        LinearLayout body=new LinearLayout(this);body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(px(16),px(18),px(16),px(36));sv.addView(body,new ScrollView.LayoutParams(-1,-2));
        text(body,"지하길   /   현장 측정",15,TEAL,true,4);
        LinearLayout card=box(body);
        headline=text(card,"측정 준비",22,INK,true,0);
        timer=text(card,"00분 00초",31,INK,true,6);
        info=text(card,"",15,MUTED,false,6);
        info.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        go=button(card,"측정 시작",TEAL,SNOW,v->start());
        stop=button(card,"측정 종료",RED,SNOW,v->stop(false));

        complete=box(body);
        text(complete,"이 기기에만 저장됨",18,INK,true,0);
        text(complete,"내보낼 때 기기의 다운로드 폴더를 선택하세요. 위치와 이동 기록이 담겨 있습니다.",14,MUTED,false,7);
        export=button(complete,"기록 내보내기 (.zip)",TEAL,SNOW,v->chooseFile());
        exportWifi=button(complete,"Wi-Fi 기록 따로 저장 (.zip)",INK,SNOW,v->chooseWifi());
        exportWifi.setVisibility(View.GONE);
        discard=button(complete,"기기 안 기록 지우기",0xfff9eeee,RED,v->confirmDiscard());

        live=box(body);
        pointStatus=text(live,"표시한 지점 없음",15,TEAL,true,0);
        marker=button(live,"기준점 표시",INK,SNOW,v->mark());
        text(live,"음량 낮춤 키도 한 번 누르면 기록됩니다.",14,MUTED,false,8);
        protect=button(live,"주머니 터치 잠금",BG,INK,v->{
            if(!locked)lock(true);
        });
        protect.setOnLongClickListener(v->{if(!locked)return false;lock(false);return true;});

        config=box(body);
        text(config,"휴대 방식과 움직임",18,INK,true,0);
        carry=picker(config,"휴대 방식",CARRY_KO);
        motion=picker(config,"이동 상태",MOTION_KO);
        AdapterView.OnItemSelectedListener onMode=new AdapterView.OnItemSelectedListener(){
            @Override public void onNothingSelected(AdapterView<?> parent){}
            @Override public void onItemSelected(AdapterView<?> parent,View view,int position,long id){
                if(capture==null||!capture.open)return;
                int c=carry.getSelectedItemPosition(),m=motion.getSelectedItemPosition();
                if(c!=modeCarry||m!=modeMotion){capture.mode(c,m);modeCarry=c;modeMotion=m;}
            }
        };
        carry.setOnItemSelectedListener(onMode);motion.setOnItemSelectedListener(onMode);
        gps=option(config,"GPS도 함께 기록하기");
        gps.setOnClickListener(v->{
            if(gps.isChecked()&&!hasLocation()){
                gps.setChecked(false);
                requestPermissions(new String[]{Manifest.permission.ACCESS_COARSE_LOCATION,
                    Manifest.permission.ACCESS_FINE_LOCATION},ASK);
            }
        });
        rotation=option(config,"휴대폰 방향도 기록하기 (회전벡터)");
        rotation.setChecked(false);
        magnetic=option(config,"자기장도 기록하기 (3축)");
        magnetic.setSaveEnabled(false);
        magnetic.setChecked(false);

        wifi=option(config,"Wi-Fi 신호도 기록하기 (선택)");
        wifi.setSaveEnabled(false);wifi.setChecked(false);
        wifi.setOnClickListener(v->{
            if(!wifi.isChecked())return;
            wifi.setChecked(false);
            new AlertDialog.Builder(this).setTitle("이번 측정에 Wi-Fi를 사용할까요?")
                .setMessage("실내 위치 추적 연구를 위해 주변 공유기 가명, 신호 세기, 주파수, 관측·수신 시각을 기록해요. 같은 설치에서 여러 경로를 연결할 수 있고 장소가 드러날 수 있어요.\n\n정확한 위치 권한이 필요해요. GPS는 별도로 선택하며 공유기 이름과 원래 주소는 저장하지 않아요. 기록은 이 기기에 남고 직접 지울 수 있어요. 저장한 ZIP은 별도로 삭제해야 해요.\n\n측정 시작 후 화면을 벗어나거나 종료하면 수집이 끝나요.")
                .setNegativeButton("사용 안 함",null)
                .setPositiveButton("동의하고 켜기",(dialog,which)->{
                    if(!foreground||capture!=null||busy)return;
                    if(hasLocation())wifi.setChecked(true);
                    else{
                        pendingWifi=true;
                        requestPermissions(new String[]{Manifest.permission.ACCESS_COARSE_LOCATION,
                            Manifest.permission.ACCESS_FINE_LOCATION},ASK_WIFI);
                    }
                }).show();
        });
        text(config,"Wi-Fi와 위치 기능을 켜세요. 신호가 30초 넘게 들어오지 않을 수도 있어요.",14,MUTED,false,1);

        controls=box(body);
        text(controls,"다음 기준점",18,INK,true,0);
        point=new EditText(this);point.setText("1");point.setHint("지점 번호");
        point.setInputType(InputType.TYPE_CLASS_NUMBER);point.setSelectAllOnFocus(true);
        point.setFilters(new InputFilter[]{new InputFilter.LengthFilter(6)});
        point.setContentDescription("지점 번호");point.setSaveEnabled(false);
        add(controls,point,-2,6);
        auto=option(controls,"표시 후 번호 1씩 증가");auto.setChecked(true);
        kind=picker(controls,"지점 종류",KIND_KO);

        LinearLayout sensorCard=box(body);
        text(sensorCard,"센서 상태",18,INK,true,0);
        quality=text(sensorCard,"",15,MUTED,false,9);
        text(body,"화면이 꺼지거나 다른 앱으로 전환되면 측정이 끝납니다. 주머니에 넣을 때는 먼저 터치 잠금을 사용하세요.",14,MUTED,false,14);
        setContentView(sv);renderIdle();
    }
    private boolean hasLocation(){
        return checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)==PackageManager.PERMISSION_GRANTED;
    }
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results){
        super.onRequestPermissionsResult(request,permissions,results);
        if(request==ASK_WIFI&&pendingWifi){
            pendingWifi=false;
            wifi.setChecked(hasLocation()&&capture==null&&!busy);
            if(!hasLocation())info.setText("정확한 위치 권한이 없어 Wi-Fi는 기록하지 않아요.");
        }
        if(request==ASK){
            gps.setChecked(hasLocation());
            if(!hasLocation())info.setText("정확한 위치 권한이 없어 GPS를 제외합니다. 나머지 센서는 기록할 수 있어요.");
        }
    }
    private static String duration(long elapsed){
        long sec=elapsed/1000000000L;
        return String.format(Locale.KOREA,"%02d분 %02d초",sec/60,sec%60);
    }
    private String hardware(){
        SensorManager sm=getSystemService(SensorManager.class);
        int[] type={Sensor.TYPE_ACCELEROMETER,Sensor.TYPE_GYROSCOPE,Sensor.TYPE_PRESSURE,
            Sensor.TYPE_ROTATION_VECTOR,Sensor.TYPE_MAGNETIC_FIELD};
        int[] channel={ACC,GYRO,BARO,ROT,MAG};
        StringBuilder sb=new StringBuilder();
        for(int i=0;i<type.length;i++){
            sb.append(CHANNEL_KO[channel[i]]).append("   ");
            try{sb.append(sm!=null&&sm.getDefaultSensor(type[i])!=null?"사용 가능":"센서 없음");}
            catch(RuntimeException unavailable){sb.append("사용 불가");}
            sb.append("\n");
        }
        return sb.append("GPS   정확한 위치 권한 선택 시 사용").toString();
    }

    private void renderIdle(){
        boolean saved=dir.exists();
        stop.setVisibility(View.GONE);live.setVisibility(View.GONE);
        go.setVisibility(saved?View.GONE:View.VISIBLE);
        config.setVisibility(saved?View.GONE:View.VISIBLE);
        controls.setVisibility(saved?View.GONE:View.VISIBLE);
        complete.setVisibility(saved?View.VISIBLE:View.GONE);
        exportWifi.setVisibility(View.GONE);
        wifi.setEnabled(true);wifi.setChecked(false);pendingWifi=false;
        gps.setEnabled(true);gps.setChecked(false);
        rotation.setEnabled(true);
        magnetic.setEnabled(true);
        magnetic.setChecked(false);
        if(!saved){
            rotation.setChecked(false);
            savedId=null;headline.setText("측정 준비");timer.setText(duration(0));
            info.setText("휴대 방식과 이동 상태를 선택하세요. 측정 중에도 바꿀 수 있어요.");
            quality.setText(hardware());return;
        }
        try{
            JSONObject meta=new JSONObject(new String(Files.readAllBytes(
                new File(dir,"meta.json").toPath()),StandardCharsets.UTF_8));
            savedId=meta.getString("session");boolean ok=meta.getBoolean("complete");
            timer.setText(duration(meta.getLong("duration_ns")));
            JSONObject channels=meta.getJSONObject("channels");
            int n=channels.getJSONObject("labels").getInt("count");
            headline.setText(ok?"측정 완료":"불완전한 기록");
            String extra="background".equals(meta.getString("stop"))?"화면을 벗어나 자동 종료됐어요.\n":"";
            info.setText(ok?extra+"기준점 "+n+"개  ·  "+savedId.substring(0,6):"저장이 중단됐어요. 확인용 파일만 내보낼 수 있습니다.");
            StringBuilder q=new StringBuilder();
            for(int i:CHANNELS){
                if((i==ROT||i==MAG)&&!channels.has(NAMES[i]))continue;
                JSONObject s=channels.getJSONObject(NAMES[i]);
                q.append(CHANNEL_KO[i]).append("   ").append(s.getLong("count")).append("건");
                if(s.getLong("count")==0)q.append(" · ").append(explain(s.getString("state")));
                if(s.getLong("rejected")>0)q.append(" · 제외 ").append(s.getLong("rejected"));
                q.append("\n");
            }
            File wi=new File(dir,WifiLog.META);
            if(wi.isFile()&&new File(dir,WifiLog.DATA).isFile()){
                try{
                    JSONObject a=new JSONObject(new String(Files.readAllBytes(wi.toPath()),StandardCharsets.UTF_8));
                    if(savedId.equals(a.getString("session"))){
                        q.append("Wi-Fi   ").append(a.getLong("accepted")).append("건 · 요청 거절 ")
                            .append(a.getLong("refused")).append("회");
                        String state=a.getString("state");
                        if(!state.equals("ON"))q.append(" · ").append(explain(state));
                        q.append("\n기본 ZIP과 Wi-Fi ZIP을 모두 저장하세요.");
                        exportWifi.setVisibility(View.VISIBLE);exportWifi.setEnabled(true);
                    }
                }catch(Exception invalid){q.append("Wi-Fi 기록을 읽을 수 없습니다.");}
            }else if(new File(dir,WifiLog.DATA).exists())q.append("Wi-Fi 기록이 불완전해요.");
            quality.setText(q.toString().trim());export.setEnabled(true);
        }catch(Exception ex){
            headline.setText("손상된 기록");timer.setText("—");info.setText("파일을 완성하지 못했습니다.");
            quality.setText("기록을 지운 뒤 새로 측정하세요.");export.setEnabled(false);
        }
    }
    private static String explain(String state){
        switch(state){
            case "DISABLED":return "꺼짐";
            case "NO_PERMISSION":return "권한 없음";
            case "ABSENT":return "센서 없음";
            case "FAILED":return "사용 불가";
            default:return "수신 대기";
        }
    }
    private void lock(boolean on){
        locked=on;
        stop.setVisibility(on?View.GONE:View.VISIBLE);marker.setVisibility(on?View.GONE:View.VISIBLE);
        config.setVisibility(on?View.GONE:View.VISIBLE);controls.setVisibility(on?View.GONE:View.VISIBLE);
        protect.setText(on?"길게 눌러 잠금 해제":"주머니 터치 잠금");
        info.setText(on?"터치 잠김 · 음량 낮춤 키로 지점 표시":"지점을 지날 때 기준점을 표시하세요.");
    }
    private void start(){
        if(!foreground||busy||capture!=null||dir.exists())return;
        modeCarry=carry.getSelectedItemPosition();modeMotion=motion.getSelectedItemPosition();
        SessionLog log;
        try{log=new SessionLog(dir,modeCarry,modeMotion,rotation.isChecked(),magnetic.isChecked());}
        catch(IOException ex){renderIdle();info.setText("저장 공간이 부족하거나 파일을 열 수 없습니다.");return;}
        capture=new Capture(this,worker,log,()->main.post(()->stop(false)));
        marked=lastId=0;lastClick=-1000000000L;
        downKeyHeld=false;
        capture.start(this,gps.isChecked(),wifi.isChecked());
        wifi.setEnabled(false);
        go.setVisibility(View.GONE);live.setVisibility(View.VISIBLE);gps.setEnabled(false);
        rotation.setEnabled(false);
        magnetic.setEnabled(false);
        stop.setEnabled(true);marker.setEnabled(true);
        headline.setText("측정 중");pointStatus.setText("표시한 지점 없음");
        lock(false);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        pulse.run();
    }
    private final Runnable pulse=new Runnable(){
        @Override public void run(){
            if(capture==null||!capture.open)return;
            long now=capture.now();timer.setText(duration(now));
            StringBuilder q=new StringBuilder();
            for(int i:CHANNELS){
                Stats s=capture.log.stats[i];q.append(CHANNEL_KO[i]).append("   ");
                if(s.state!=State.ON)q.append(explain(s.state.name()));
                else{
                    q.append(s.count).append("건");
                    if(now-s.recv>(i==GPS?4000000000L:2000000000L))q.append(" · 수신 끊김");
                    else if(i==GPS)q.append(" · 오차 ").append(Math.round(s.quality)).append("m");
                    else if(s.quality<=0)q.append(" · 품질 미확인");
                    else q.append(" · 수신 중");
                }
                q.append("\n");
            }
            if(capture.wifi!=null){
                WifiLog w=capture.wifi.log;
                q.append("Wi-Fi   ").append(w.accepted).append("건");
                if(w.state!=WifiLog.State.ON)q.append(" · ").append(explain(w.state.name()));
                if(w.refused>0)q.append(" · 요청 거절 ").append(w.refused).append("회");
            }else if(capture.wifiUnavailable)q.append("Wi-Fi   사용 불가");
            quality.setText(q.toString().trim());
            marker.setText("기준점 "+point.getText()+" 표시");
            main.postDelayed(this,500);
        }
    };
    private void mark(){
        if(capture==null||!capture.open)return;
        long time=capture.now();
        if(time-lastClick<350000000L)return;
        int id;
        try{id=Integer.parseInt(point.getText().toString());}
        catch(NumberFormatException error){id=0;}
        if(id<1||id>999999){pointStatus.setText("1~999999 사이의 번호를 입력하세요.");return;}
        lastClick=time;lastId=id;marked++;
        capture.point(time,id,kind.getSelectedItemPosition());
        pointStatus.setText("최근 "+lastId+"번  ·  총 "+marked+"개");
        if(auto.isChecked()&&id<999999)point.setText(Integer.toString(id+1));
        marker.setText("기준점 "+point.getText()+" 표시");
    }
    @Override public boolean dispatchKeyEvent(KeyEvent e){
        if(e.getKeyCode()==KeyEvent.KEYCODE_VOLUME_DOWN&&(downKeyHeld||foreground&&capture!=null&&capture.open)){
            if(e.getAction()==KeyEvent.ACTION_DOWN&&!downKeyHeld&&e.getRepeatCount()==0){
                downKeyHeld=true;mark();
            }else if(e.getAction()==KeyEvent.ACTION_UP)downKeyHeld=false;
            return true;
        }
        return super.dispatchKeyEvent(e);
    }
    private void stop(boolean background){
        if(capture==null||!capture.open)return;
        main.removeCallbacks(pulse);
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        stop.setEnabled(false);marker.setEnabled(false);busy=true;
        headline.setText("기록 저장 중");live.setVisibility(View.GONE);
        capture.stop(background,()->main.post(()->{
            capture=null;busy=false;locked=false;
            if(!isDestroyed())renderIdle();
        }));
    }
    private void chooseWifi(){
        if(busy||capture!=null||savedId==null||!new File(dir,WifiLog.META).isFile())return;
        new AlertDialog.Builder(this).setTitle("Wi-Fi 기록을 기기에 저장할까요?")
            .setMessage("이동 경로를 알아낼 수 있는 파일입니다. 동기화하지 않는 기기 내부 폴더를 선택하세요.")
            .setNegativeButton("취소",null).setPositiveButton("기기에 저장",(d,v)->chooseFile(true)).show();
    }
    private void chooseFile(){chooseFile(false);}
    private void chooseFile(boolean radio){
        if(busy||capture!=null||!dir.exists()||savedId==null)return;
        Intent request=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_LOCAL_ONLY,true)
            .putExtra(Intent.EXTRA_TITLE,(radio?"jihagil-wifi-":"jihagil-")+savedId+".zip").setType("application/zip");
        try{startActivityForResult(request,radio?SAVE_WIFI:SAVE);}
        catch(ActivityNotFoundException ex){info.setText("저장 위치를 선택할 수 없습니다.");}
    }
    @Override protected void onActivityResult(int request,int code,Intent data){
        super.onActivityResult(request,code,data);
        final boolean radio=request==SAVE_WIFI;
        if((request!=SAVE&&!radio)||code!=RESULT_OK||busy||capture!=null||data==null||data.getData()==null)return;
        final Uri uri=data.getData();
        busy=true;exportWifi.setEnabled(false);export.setEnabled(false);discard.setEnabled(false);info.setText("ZIP 파일 저장 중…");
        worker.post(()->{
            String message;
            try{
                if(radio)WifiLog.export(dir,getContentResolver().openOutputStream(uri,"w"));
                else SessionLog.export(dir,getContentResolver().openOutputStream(uri,"w"));
                message="저장했습니다. 파일을 확인한 뒤 기기 안 기록을 지우면 다시 측정할 수 있어요.";
            }catch(IOException|RuntimeException ex){
                message="내보내지 못했어요. 기기 안 기록은 남아 있습니다.";
            }
            final String result=message;
            main.post(()->{
                if(isDestroyed())return;
                busy=false;exportWifi.setEnabled(true);export.setEnabled(true);discard.setEnabled(true);info.setText(result);
            });
        });
    }
    private void confirmDiscard(){
        if(busy||capture!=null)return;
        new AlertDialog.Builder(this).setTitle("기기 안 기록을 지울까요?")
            .setMessage("앱에 보관 중인 기록은 복구할 수 없습니다. 내보낸 ZIP은 유지됩니다.")
            .setNegativeButton("취소",null)
            .setPositiveButton("기록 지우기",(d,v)->{
                if(!busy&&capture==null){
                    boolean ok=SessionLog.discard(dir);
                    point.setText("1");kind.setSelection(0);
                    renderIdle();if(!ok)info.setText("기록을 모두 지우지 못했습니다.");
                }
            }).show();
    }
    @Override protected void onResume(){
        super.onResume();foreground=true;
        if(capture==null&&!busy&&!hasLocation()){
            gps.setChecked(false);wifi.setChecked(false);
        }
    }
    @Override protected void onPause(){
        foreground=false;stop(true);downKeyHeld=false;super.onPause();
    }
    @Override protected void onDestroy(){
        stop(true);super.onDestroy();
    }
}
