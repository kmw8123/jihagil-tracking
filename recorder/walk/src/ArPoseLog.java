package kr.jihagil.recorder;

import java.io.BufferedWriter;
import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;

/**
 * Called only by the AR thread. Keep the camera and Frame clocks separate.
 * Raw frame times may not use the boot clock. Never export wall time, uptime
 * or boot time; the sidecar contains session-local deltas only.
 */
final class ArPoseLog implements Closeable {
    private static final long SECOND = 1000000000L;
    private final BufferedWriter poses, clocks;
    private final long start;
    private long firstFrame = -1, firstCamera = -1, lastFrame = -1;
    private long lastTime = -1, lastRecv = -1, flushed = -1;
    private long arrivalOffset = Long.MAX_VALUE;
    private boolean fallback, receiptOnly;
    String state = "paused", reason = "INITIALIZING";

    private static BufferedWriter create(File dir, String name) throws IOException {
        return Files.newBufferedWriter(new File(dir, name).toPath(), StandardCharsets.UTF_8,
                StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
    }

    ArPoseLog(File dir, long start) throws IOException {
        this.start = start;
        poses = create(dir, "pose.csv");
        try {
            clocks = create(dir, "pose_clock.csv");
        } catch (IOException | RuntimeException ex) {
            poses.close();
            throw ex;
        }
        try {
            poses.write("t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason\n");
            clocks.write("t_ns,recv_ns,source,camera_delta_ns,frame_delta_ns\n");
            poses.flush();
            clocks.flush();
        } catch (IOException ex) {
            close();
            throw ex;
        }
    }

    private static boolean valid(float[] pose) {
        if (pose == null || pose.length != 7) return false;
        for (float v : pose) if (!Float.isFinite(v)) return false;
        float norm2 = 0;
        for (int i=3; i<7; i++) norm2 += pose[i]*pose[i];
        return Math.abs(norm2 - 1f) < .005f;
    }

    /**
     * A REALTIME camera reports the SensorEvent time base. UNKNOWN may be
     * approximately uptime, or a different monotonic clock. In that case
     * retain the estimate type explicitly, never silently claim exact sync.
     */
    boolean append(long frame, long camera, long received, long uptime, boolean realtime,
                   String tracking, String why, float[] pose) throws IOException {
        long recv = received - start;
        if (frame <= 0 || frame <= lastFrame || recv < 0 || recv < lastRecv) return false;
        if (firstFrame < 0) firstFrame = frame;
        if (firstCamera < 0 && camera > 0) firstCamera = camera;
        long frameDelta = frame - firstFrame;
        // Envelope of received offsets is causal and cannot project into the future.
        arrivalOffset = Math.min(arrivalOffset, recv - frameDelta);
        long t;
        String source;
        if (realtime && camera > 0) {
            t = camera - start;
            source = "realtime";
        } else {
            long lag = uptime - camera;
            // A many-second mismatch is not plausible for a live camera.
            // The 1 s check is a guard only, not an accuracy guarantee.
            if (lag < 0 || lag > SECOND || camera <= 0) fallback = true;
            if (fallback) {
                t = frameDelta + arrivalOffset;
                source = "arrival_estimate";
                // A driver can return a frame counter that advances at a different
                // rate. Do not compress a long walk into the first second.
                if (recv - t > 400000000L) receiptOnly = true;
                if (receiptOnly) {
                    t = recv;
                    source = "receipt_only";
                }
            } else {
                t = recv - lag;
                source = "uptime_estimate";
            }
        }
        lastFrame = frame;
        if (t < 0 || t > recv || t <= lastTime) return false;
        if ("tracking".equals(tracking) && !valid(pose)) {
            tracking = "paused";
            why = "INVALID_POSE";
        }
        state = tracking;
        reason = why;
        String prefix = t + "," + recv + ",";
        StringBuilder line = new StringBuilder(128).append(prefix).append(state);
        for (int i=0; i<7; i++) {
            line.append(',');
            if ("tracking".equals(state)) line.append(pose[i]);
        }
        poses.write(line.append(',').append(reason).append('\n').toString());
        String cameraDelta = camera > 0 ? Long.toString(camera-firstCamera) : "";
        clocks.write(prefix + source + "," + cameraDelta + "," + frameDelta + "\n");
        lastTime = t;
        lastRecv = recv;
        if (flushed < 0 || recv - flushed >= SECOND) {
            poses.flush();
            clocks.flush();
            flushed = recv;
        }
        return true;
    }

    @Override public void close() throws IOException {
        try { poses.close(); } finally { clocks.close(); }
    }
}
