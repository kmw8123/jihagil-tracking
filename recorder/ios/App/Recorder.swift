import ARKit
import AVFoundation
import CoreLocation
import CoreMotion
import SwiftUI

/// All delegates and sensor handlers run on the main queue. Never queue ARFrames or camera images.
final class Recorder: NSObject, ObservableObject, CLLocationManagerDelegate, ARSessionDelegate {
    @Published private(set) var active = false
    @Published private(set) var waiting = false
    @Published private(set) var elapsed = 0
    @Published private(set) var status = "측정 준비 완료"
    @Published private(set) var detail = "휴대폰을 세워 카메라가 앞을 보게 해 주세요."
    @Published private(set) var tracking = false
    @Published private(set) var note = "사진과 영상은 저장하지 않아요."
    private let location = CLLocationManager()
    private let motion = CMMotionManager()
    private let altimeter = CMAltimeter()
    private var ar: ARSession?
    private var session: WalkLog?
    private var timer: Timer?
    private var request = UUID()
    private var lastFrame: Double = 0

    override init() {
        super.init()
        location.delegate = self
        location.desiredAccuracy = kCLLocationAccuracyBest
        location.activityType = .fitness
        location.pausesLocationUpdatesAutomatically = false
    }

    func begin() {
        guard !active, !waiting else { return }
        guard ARWorldTrackingConfiguration.isSupported,
              motion.isAccelerometerAvailable, motion.isGyroAvailable else {
            status = "측정할 수 없어요"
            detail = "공간 추적과 움직임 센서를 지원하는 iPhone이 필요해요."
            return
        }
        waiting = true
        status = "권한 확인 중"
        detail = "이동 경로 측정을 위해 카메라 접근을 허용해 주세요."
        let token = UUID()
        request = token
        AVCaptureDevice.requestAccess(for: .video) { [weak self] allowed in
            DispatchQueue.main.async {
                guard let self, self.waiting, self.request == token else { return }
                if !allowed {
                    self.waiting = false
                    self.status = "카메라 권한이 필요해요"
                    self.detail = "설정에서 지하길의 카메라 접근을 허용해 주세요."
                } else if self.location.authorizationStatus == .notDetermined {
                    self.detail = "위치 사용을 허용하면 수신 좌표도 함께 기록해요."
                    self.location.requestWhenInUseAuthorization()
                } else {
                    self.startIfReady()
                }
            }
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        if waiting { startIfReady() }
        if active && canLocate { manager.startUpdatingLocation() }
    }
    private var canLocate: Bool {
        location.authorizationStatus == .authorizedWhenInUse || location.authorizationStatus == .authorizedAlways
    }

    func startIfReady() {
        guard waiting, AVCaptureDevice.authorizationStatus(for: .video) == .authorized,
              location.authorizationStatus != .notDetermined,
              UIApplication.shared.applicationState == .active else { return }
        waiting = false
        let file: WalkLog
        do { file = try WalkLog() } catch {
            status = "기록을 시작하지 못했어요"
            detail = "저장 공간을 확인한 후 다시 시도해 주세요."
            return
        }
        session = file
        active = true
        elapsed = 0
        lastFrame = file.start
        UIApplication.shared.isIdleTimerDisabled = true
        setTracking(false, "주변을 천천히 비춰 주세요.")
        note = "센서 연결 중"
        motion.accelerometerUpdateInterval = 0.01
        motion.gyroUpdateInterval = 0.01
        motion.magnetometerUpdateInterval = 0.04
        motion.startAccelerometerUpdates(to: .main) { [weak self, weak file] d, e in
            guard let self, let file, file === self.session else { return }
            guard let d, e == nil else { self.finish(.error, "acc_error"); return }
            let a = d.acceleration
            let g = -9.80665
            file.inertial("acc", d.timestamp, a.x*g, a.y*g, a.z*g)
        }
        motion.startGyroUpdates(to: .main) { [weak self, weak file] d, e in
            guard let self, let file, file === self.session else { return }
            guard let d, e == nil else { self.finish(.error, "gyro_error"); return }
            let r = d.rotationRate
            file.inertial("gyro", d.timestamp, r.x, r.y, r.z)
        }
        if motion.isMagnetometerAvailable {
            motion.startMagnetometerUpdates(to: .main) { [weak file] d, _ in
                guard let d else { return }
                let b = d.magneticField
                file?.inertial("mag", d.timestamp, b.x, b.y, b.z)
            }
        }
        if CMAltimeter.isRelativeAltitudeAvailable() {
            altimeter.startRelativeAltitudeUpdates(to: .main) { [weak file] d, _ in
                guard let d else { return }
                file?.inertial("baro", d.timestamp, d.pressure.doubleValue * 10)
            }
        }
        if canLocate { location.startUpdatingLocation() }
        let world = ARWorldTrackingConfiguration()
        world.worldAlignment = .gravity
        world.isLightEstimationEnabled = false
        let camera = ARSession()
        ar = camera
        camera.delegateQueue = .main
        camera.delegate = self
        camera.run(world)
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            self?.tick()
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        for loc in locations where CLLocationCoordinate2DIsValid(loc.coordinate) {
            session?.fix(measured: loc.timestamp, lat: loc.coordinate.latitude,
                         lon: loc.coordinate.longitude, accuracy: loc.horizontalAccuracy)
        }
    }
    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // A location outage must not interrupt synchronized sensor recording.
    }

    private func setTracking(_ ok: Bool, _ hint: String) {
        guard hint != detail || ok != tracking else { return }
        tracking = ok
        status = ok ? "경로 추적 중" : "경로 추적 대기"
        detail = hint
    }
    func session(_ camera: ARSession, didUpdate frame: ARFrame) {
        guard camera === ar, let file = session else { return }
        lastFrame = WalkLog.now
        switch frame.camera.trackingState {
        case .normal:
            let m = frame.camera.transform
            let p = m.columns.3
            let q = simd_quatf(m).vector
            let prior = file.tracked
            file.pose(frame.timestamp, values: [p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            if file.tracked > prior { setTracking(true, "카메라를 가리지 않고 걸어 주세요.") }
            else { setTracking(false, "카메라 시각을 확인하고 있어요.") }
        case .limited(let reason):
            let state: (String,String)
            switch reason {
            case .initializing: state = ("initializing", "주변을 천천히 비춰 주세요.")
            case .excessiveMotion: state = ("motion", "추적이 끊겼어요. 휴대폰을 천천히 움직여 주세요.")
            case .insufficientFeatures: state = ("features", "추적이 끊겼어요. 밝은 벽이나 기둥을 비춰 주세요.")
            case .relocalizing: state = ("relocalizing", "추적이 끊겼어요. 직전에 지나온 곳을 비춰 주세요.")
            @unknown default: state = ("limited", "카메라가 앞을 향하는지 확인해 주세요.")
            }
            file.pose(frame.timestamp, reason: state.0)
            setTracking(false, state.1)
        case .notAvailable:
            file.pose(frame.timestamp, reason: "unavailable")
            setTracking(false, "카메라를 준비하고 있어요.")
        @unknown default:
            file.pose(frame.timestamp, reason: "unknown")
            setTracking(false, "경로를 확인할 수 없어요.")
        }
    }

    private func tick() {
        guard let file = session else { return }
        elapsed = Int(file.elapsed)
        if WalkLog.now - lastFrame > 1.5 {
            setTracking(false, "추적이 끊겼어요. 카메라를 확인해 주세요.")
            file.pose(WalkLog.now, reason: "frame_gap")
        }
        let pos = canLocate ? (file.recent("gps", within: 10) ? "위치 수신" : "위치 대기") : "위치 권한 꺼짐"
        let imu = file.recent("acc", within: 1) && file.recent("gyro", within: 1)
        let pressure = CMAltimeter.isRelativeAltitudeAvailable() ? (file.recent("baro", within: 5) ? "기압 수신" : "기압 대기") : "기압계 없음"
        note = [imu ? "움직임 수신" : "움직임 대기", pos, pressure].joined(separator: " · ")
        do { try file.saveProgress() } catch { finish(.error, "storage_error") }
    }

    func sessionWasInterrupted(_ camera: ARSession) {
        if camera === ar { finish(.interrupted, "camera_interrupt") }
    }
    func session(_ camera: ARSession, didFailWithError error: Error) {
        if camera === ar { finish(.error, "camera_error") }
    }
    func leave() {
        waiting = false
        if active { finish(.interrupted, "background") }
    }
    func stop() {
        if waiting {
            waiting = false
            status = "측정을 취소했어요"
            detail = "데이터 모으기를 눌러 다시 시작하세요."
        } else { finish(.complete, "user") }
    }
    private func finish(_ result: WalkLog.Status, _ reason: String) {
        guard let file = session else { return }
        session = nil
        active = false
        tracking = false
        timer?.invalidate()
        timer = nil
        UIApplication.shared.isIdleTimerDisabled = false
        ar?.delegate = nil
        ar?.pause()
        ar = nil
        motion.stopAccelerometerUpdates()
        motion.stopGyroUpdates()
        motion.stopMagnetometerUpdates()
        altimeter.stopRelativeAltitudeUpdates()
        location.stopUpdatingLocation()
        elapsed = Int(file.elapsed)
        let final: WalkLog.Status = result == .complete && !file.usable ? .error : result
        do {
            try file.finish(final, reason: reason)
            switch final {
            case .complete: status = "기록을 저장했어요"
            case .interrupted: status = "측정이 중단됐어요"
            case .error: status = "기록이 불완전해요"
            }
            detail = "파일 › 나의 iPhone › 지하길"
            note = file.folder.lastPathComponent
        } catch {
            status = "저장 공간을 확인해 주세요"
            detail = "기록을 끝까지 저장하지 못했어요."
            note = file.folder.lastPathComponent
        }
    }
}
