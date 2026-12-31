package kr.jihagil.recorder;

import java.io.File;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.util.List;

/** Pure JVM tests; no camera, location, device or private recording required. */
public final class ArPoseLogTest {
    static final long MS = 1000000L, ORIGIN = 450000L*MS, UP = 10000L*MS;
    static final float[] P = {2.5f, 0, -3, 0, 0, 0, 1};

    public static void main(String[] args) throws Exception {
        File root = new File(args[0]);
        File direct = Files.createTempDirectory(root.toPath(), "realtime-").toFile();
        try (ArPoseLog log = new ArPoseLog(direct, ORIGIN)) {
            assert !log.append(0, 0, ORIGIN, UP, true, "paused", "INITIALIZING", null);
            assert !log.append(70, ORIGIN-MS, ORIGIN, UP, true, "paused", "INITIALIZING", null);
            assert log.append(90, ORIGIN+MS, ORIGIN+10*MS, UP, true, "tracking", "", P);
            assert !log.append(90, ORIGIN+2*MS, ORIGIN+20*MS, UP, true, "tracking", "", P);
            assert !log.append(91, ORIGIN+MS, ORIGIN+21*MS, UP, true, "tracking", "", P);
            assert !log.append(92, ORIGIN+50*MS, ORIGIN+21*MS, UP, true, "tracking", "", P);
            assert log.append(93, ORIGIN+25*MS, ORIGIN+30*MS, UP, true, "paused", "EXCESSIVE_MOTION", P);
            float[] nan = P.clone();
            nan[0] = Float.NaN;
            assert log.append(94, ORIGIN+30*MS, ORIGIN+31*MS, UP, true, "tracking", "", nan);
            assert log.append(95, ORIGIN+31*MS, ORIGIN+36*MS, UP, true, "tracking", "", new float[7]);
            assert log.append(96, ORIGIN+60*MS, ORIGIN+66*MS, UP, true, "tracking", "", P);
            assert log.append(97, ORIGIN+95*MS, ORIGIN+99*MS, UP, true, "stopped", "TRACKING_STOPPED", P);
        }
        try (ArPoseLog ignored = new ArPoseLog(direct, ORIGIN)) {
            throw new AssertionError("overwriting earlier poses");
        } catch (FileAlreadyExistsException expected) { }
        List<String> p = Files.readAllLines(direct.toPath().resolve("pose.csv"));
        List<String> c = Files.readAllLines(direct.toPath().resolve("pose_clock.csv"));
        assert p.size() == 7 && c.size() == p.size();
        assert p.get(0).equals("t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason");
        assert p.get(1).equals("1000000,10000000,tracking,2.5,0.0,-3.0,0.0,0.0,0.0,1.0,");
        assert p.get(2).endsWith("paused,,,,,,,,EXCESSIVE_MOTION");
        assert p.get(3).endsWith("paused,,,,,,,,INVALID_POSE");
        assert p.get(4).endsWith("paused,,,,,,,,INVALID_POSE");
        assert p.get(6).endsWith("stopped,,,,,,,,TRACKING_STOPPED");
        for (int i=1; i<p.size(); i++) {
            String[] pose = p.get(i).split(",", -1), clock = c.get(i).split(",", -1);
            assert pose.length == 11 && clock.length == 5;
            assert pose[0].equals(clock[0]) && pose[1].equals(clock[1]);
            assert clock[2].equals("realtime");
        }
        File approx = Files.createTempDirectory(root.toPath(), "unknown-").toFile();
        try (ArPoseLog log = new ArPoseLog(approx, ORIGIN)) {
            assert log.append(400*MS, UP+60*MS, ORIGIN+100*MS, UP+100*MS, false, "tracking", "", P);
            assert log.append(430*MS, UP+90*MS, ORIGIN+151*MS, UP+151*MS, false, "tracking", "", P);
            assert log.append(460*MS, 0, ORIGIN+181*MS, UP+181*MS, false, "tracking", "", P);
            assert log.append(490*MS, 1, ORIGIN+210*MS, UP+210*MS, false, "tracking", "", P);
            assert log.append(491*MS, 0, ORIGIN+902*MS, UP+902*MS, false, "tracking", "", P);
        }
        c = Files.readAllLines(approx.toPath().resolve("pose_clock.csv"));
        assert c.get(1).equals("60000000,100000000,uptime_estimate,0,0");
        assert c.get(2).equals("90000000,151000000,uptime_estimate,30000000,30000000");
        assert c.get(3).equals("160000000,181000000,arrival_estimate,,60000000");
        assert c.get(4).startsWith("190000000,210000000,arrival_estimate,");
        assert c.get(5).startsWith("902000000,902000000,receipt_only,");
        System.out.println("AR pose clocks, monotonicity, status, pose validity, non-overwrite OK");
    }
}
