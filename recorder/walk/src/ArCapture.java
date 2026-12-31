package kr.jihagil.recorder;

import android.content.Context;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;

import com.google.ar.core.Camera;
import com.google.ar.core.Config;
import com.google.ar.core.Frame;
import com.google.ar.core.Pose;
import com.google.ar.core.Session;
import com.google.ar.core.TrackingFailureReason;
import com.google.ar.core.TrackingState;

import java.io.File;
import java.util.Locale;

/**
 * Single-use foreground ARCore reader. The activity handles installation,
 * permission and stop on pause. No image acquisition, preview or video recording.
 * One worker owns all Session, EGL and writer operations until onFinished.
 */
final class ArCapture {
    interface Listener {
        void onStatus(String state, String reason);
        void onFinished(String error);
    }

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Context context;
    private final File directory;
    private final long startNs;
    private final Listener listener;
    private boolean started;
    private volatile boolean stopping;
    volatile long lastReceipt;
    private String lastState = "", lastReason = "";

    ArCapture(Context ctx, File directory, long startNs, Listener listener) {
        this.context = ctx.getApplicationContext();
        this.directory = directory;
        this.startNs = startNs;
        this.listener = listener;
    }

    synchronized void start() {
        if (started) throw new IllegalStateException("Already started");
        started = true;
        new Thread(this::run, "Jihagil-AR").start();
    }

    // Do not race Session.update with pause/close or block on the UI thread.
    void stop() { stopping = true; }

    private void status(String state, String reason) {
        if (lastState.equals(state) && lastReason.equals(reason)) return;
        lastState = state;
        lastReason = reason;
        main.post(() -> { if (!stopping) listener.onStatus(state, reason); });
    }

    private void run() {
        String error = "";
        try (ArPoseLog log = new ArPoseLog(directory, startNs);
             Offscreen gl = new Offscreen()) {
            if (!stopping) {
                status("paused", "INITIALIZING");
                if (!stopping) error = record(log, gl);
            }
        } catch (Exception | LinkageError ex) {
            // Never propagate a runtime exception message containing paths or IDs.
            error = ex.getClass().getSimpleName();
        }
        final String result = error;
        main.post(() -> listener.onFinished(result));
    }

    private boolean realtimeClock(Session session) {
        try {
            CameraManager manager = context.getSystemService(CameraManager.class);
            if (manager == null) return false;
            String id = session.getCameraConfig().getCameraId();
            Integer value = manager.getCameraCharacteristics(id).get(
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
            return value != null && value == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME;
        } catch (CameraAccessException | IllegalArgumentException | SecurityException ex) {
            return false;
        }
    }

    private String record(ArPoseLog log, Offscreen gl) throws Exception {
        Session session = new Session(context);
        boolean resumed = false;
        try {
            if (stopping) return "";
            Config cfg = new Config(session);
            cfg.setUpdateMode(Config.UpdateMode.BLOCKING);
            cfg.setPlaneFindingMode(Config.PlaneFindingMode.DISABLED);
            cfg.setLightEstimationMode(Config.LightEstimationMode.DISABLED);
            // Pose-only capture never needs an image. Avoid a second GL context
            // and its device-specific EGL configuration on modern Android.
            boolean hardware=android.os.Build.VERSION.SDK_INT>=27;
            if(hardware) {
                cfg.setTextureUpdateMode(Config.TextureUpdateMode.EXPOSE_HARDWARE_BUFFER);
                try { session.configure(cfg); }
                catch(com.google.ar.core.exceptions.UnsupportedConfigurationException e){hardware=false;}
            }
            if(!hardware){
                gl.open();
                cfg.setTextureUpdateMode(Config.TextureUpdateMode.BIND_TO_TEXTURE_EXTERNAL_OES);
                session.configure(cfg);
                session.setCameraTextureNames(gl.texture);
            }
            boolean realtime = realtimeClock(session);
            if (stopping) return "";
            session.resume();
            resumed = true;
            long lastGood = SystemClock.elapsedRealtimeNanos();
            long prevFrame = -1L;
            float[] xyzq = new float[7];
            while (!stopping) {
                Frame frame = session.update();
                long recv = SystemClock.elapsedRealtimeNanos();
                long uptime = SystemClock.uptimeMillis() * 1000000L;
                if (stopping) break;
                long stamp = frame.getTimestamp();
                if (stamp > 0 && stamp > prevFrame) {
                    prevFrame = stamp;
                    Camera camera = frame.getCamera();
                    TrackingState state = camera.getTrackingState();
                    String reason = "";
                    if (state == TrackingState.TRACKING) {
                        // Physical camera to AR world in metres, +Y up, -Z forward.
                        Pose pose = camera.getPose();
                        pose.getTranslation(xyzq, 0);
                        pose.getRotationQuaternion(xyzq, 3);
                    } else if (state == TrackingState.PAUSED) {
                        TrackingFailureReason why = camera.getTrackingFailureReason();
                        reason = why == TrackingFailureReason.NONE ? "INITIALIZING" : why.name();
                    } else {
                        reason = "TRACKING_STOPPED";
                    }
                    if (log.append(stamp, frame.getAndroidCameraTimestamp(), recv, uptime, realtime,
                            state.name().toLowerCase(Locale.ROOT), reason, xyzq)) {
                        lastReceipt=recv-startNs;
                        status(log.state, log.reason);
                        lastGood = recv;
                    }
                    // Do not silently create a new session: its coordinates would
                    // be in a different world and break any continuous reference.
                    if (state == TrackingState.STOPPED) return "TRACKING_STOPPED";
                }
                // In blocking mode ARCore may yield the previous Frame on timeout.
                if (recv - lastGood >= 1000000000L) status("paused", "NO_NEW_FRAME");
                if (recv - lastGood >= 10000000000L) return "FRAME_TIMEOUT";
            }
            return "";
        } finally {
            try { if (resumed) session.pause(); }
            finally { session.close(); }
        }
    }

    /** EGL pbuffer and a genuine OES texture, both local to the session thread. */
    private static final class Offscreen implements AutoCloseable {
        private EGLDisplay display = EGL14.EGL_NO_DISPLAY;
        private EGLContext eglContext = EGL14.EGL_NO_CONTEXT;
        private EGLSurface surface = EGL14.EGL_NO_SURFACE;
        private boolean current, initialized;
        private final int[] texture = new int[1];

        private static void check(boolean ok) {
            if (!ok) throw new IllegalStateException("AR offscreen context unavailable");
        }

        void open() {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
            check(display != EGL14.EGL_NO_DISPLAY);
            int[] version = new int[2];
            initialized = EGL14.eglInitialize(display, version, 0, version, 1);
            check(initialized);
            int[] flags = {
                EGL14.EGL_RENDERABLE_TYPE, 0x40, // EGL_OPENGL_ES3_BIT_KHR
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT | EGL14.EGL_WINDOW_BIT,
                EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8, EGL14.EGL_DEPTH_SIZE, 16,
                EGL14.EGL_NONE
            };
            EGLConfig[] configs = new EGLConfig[1];
            int[] count = new int[1];
            check(EGL14.eglChooseConfig(display, flags, 0, configs, 0, 1, count, 0)
                    && count[0] > 0);
            eglContext = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
                    new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
            check(eglContext != EGL14.EGL_NO_CONTEXT);
            surface = EGL14.eglCreatePbufferSurface(display, configs[0],
                    new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
            check(surface != EGL14.EGL_NO_SURFACE);
            current = EGL14.eglMakeCurrent(display, surface, surface, eglContext);
            check(current);
            int target = GLES11Ext.GL_TEXTURE_EXTERNAL_OES;
            GLES20.glGenTextures(1, texture, 0);
            check(texture[0] != 0);
            GLES20.glBindTexture(target, texture[0]);
            GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            check(GLES20.glGetError() == GLES20.GL_NO_ERROR);
        }

        @Override public void close() {
            if (!initialized) return;
            if (current) {
                if (texture[0] != 0) GLES20.glDeleteTextures(1, texture, 0);
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE,
                        EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
            }
            if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface);
            if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, eglContext);
            EGL14.eglTerminate(display);
            EGL14.eglReleaseThread();
        }
    }
}
