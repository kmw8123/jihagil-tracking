import Foundation

/// All times on disk are relative to this start. Only numbers and fixed labels enter CSV.
final class WalkLog {
    enum Stream: String, CaseIterable {
        case imu, location, pose
        var header: String {
            switch self {
            case .imu: return "t_ns,recv_ns,kind,x,y,z"
            case .location: return "t_ns,recv_ns,provider,lat,lon,accuracy_m"
            case .pose: return "t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason"
            }
        }
    }

    enum Status: String { case complete, interrupted, error }
    private struct Meta: Encodable {
        let schema = "jihagil.walk.v2"
        let platform = "ios"
        #if targetEnvironment(simulator)
        let synthetic = true
        #endif
        let session_id: String
        let duration_ns: Int64
        let status: String
    }

    static var now: TimeInterval { ProcessInfo.processInfo.systemUptime }
    let folder: URL
    let start: TimeInterval
    private var handles = [Stream:FileHandle]()
    private var pending = [Stream:Data]()
    private var last = [String:Int64]()
    private var receipt: Int64 = 0
    private var closed = false
    private(set) var tracked = 0
    private var lastLocation: Date?
    var elapsed: TimeInterval { max(0, Self.now - start) }
    var hasCore: Bool { last["acc"] != nil && last["gyro"] != nil }
    var usable: Bool { hasCore && tracked > 0 }
    func recent(_ key: String, within limit: Double) -> Bool {
        guard let stamp = last[key] else { return false }
        return elapsed - Double(stamp) / 1e9 <= limit
    }

    init() throws {
        let fm = FileManager.default
        let docs = try fm.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let label = DateFormatter()
        label.locale = Locale(identifier: "en_US_POSIX")
        label.dateFormat = "yyyyMMdd-HHmmss"
        let id = label.string(from: Date()) + "-" + String(UUID().uuidString.prefix(8))
        var url = docs.appendingPathComponent(id, isDirectory: true)
        try fm.createDirectory(at: url, withIntermediateDirectories: false)
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        try url.setResourceValues(flags)
        self.folder = url
        self.start = Self.now
        for s in Stream.allCases {
            let file = url.appendingPathComponent(s.rawValue + ".csv")
            try Data((s.header + "\n").utf8).write(to: file, options: [.withoutOverwriting])
            let handle = try FileHandle(forWritingTo: file)
            try handle.seekToEnd()
            handles[s] = handle
        }
        // Until a successful final checkpoint, even force-quit sessions remain incomplete.
        try checkpoint(.interrupted)
    }

    private func append(_ stream: Stream, key: String, sampled: Double, arrived: Double, line: String) {
        guard !closed, sampled.isFinite, arrived.isFinite, sampled >= start,
              sampled <= arrived, arrived - start < 1e8 else { return }
        let t = Int64((sampled - start) * 1e9)
        let recv = Int64((arrived - start) * 1e9)
        guard t > (last[key] ?? -1), recv >= receipt else { return }
        last[key] = t
        receipt = recv
        pending[stream, default: Data()].append(contentsOf: "\(t),\(recv),\(line)\n".utf8)
    }

    func inertial(_ kind: String, _ stamp: Double, _ x: Double, _ y: Double? = nil, _ z: Double? = nil) {
        let at = Self.now
        guard x.isFinite, y?.isFinite != false, z?.isFinite != false,
              abs(x) <= 1e6, abs(y ?? 0) <= 1e6, abs(z ?? 0) <= 1e6 else { return }
        if kind == "baro", !(x > 200 && x < 1200) { return }
        let pair: String
        if let y, let z { pair = "\(y),\(z)" } else { pair = "," }
        append(.imu, key: kind, sampled: stamp, arrived: at, line: "\(kind),\(x),\(pair)")
    }

    func fix(measured: Date, lat: Double, lon: Double, accuracy: Double) {
        let at = Self.now
        // Pair Date and uptime at each callback, never reuse an offset from an earlier fix.
        let age = Date().timeIntervalSince(measured)
        guard age >= 0, age.isFinite, accuracy >= 0, accuracy.isFinite,
              abs(lat) <= 90, abs(lon) <= 180 else { return }
        if let lastLocation, measured <= lastLocation { return }
        let before = last["gps"]
        append(.location, key: "gps", sampled: at - age, arrived: at,
               line: "corelocation,\(lat),\(lon),\(accuracy)")
        if last["gps"] != before { lastLocation = measured }
    }

    func pose(_ stamp: Double, values: [Float]? = nil, reason: String = "", stopped: Bool = false) {
        let at = Self.now
        let before = last["pose"]
        // Never fabricate an in-time tracking point from a late or mismatched frame clock.
        guard stopped || (stamp <= at && at - stamp <= 0.4 && stamp >= start) else {
            append(.pose, key: "pose", sampled: at, arrived: at, line: "paused,,,,,,,,frame_clock")
            return
        }
        if let values, values.count == 7, values.allSatisfy({ $0.isFinite }) {
            let coordinates = values.map { String($0) }.joined(separator: ",")
            append(.pose, key: "pose", sampled: stamp, arrived: at, line: "tracking,\(coordinates),")
            if last["pose"] != before { tracked += 1 }
        } else {
            let state = stopped ? "stopped" : "paused"
            append(.pose, key: "pose", sampled: stamp, arrived: at, line: state + String(repeating: ",", count: 8) + reason)
        }
    }

    private func checkpoint(_ status: Status) throws {
        for s in Stream.allCases {
            if let bytes = pending[s], !bytes.isEmpty {
                guard let file = handles[s] else { throw CocoaError(.fileWriteUnknown) }
                try file.write(contentsOf: bytes)
                pending[s] = Data()
                try file.synchronize()
            }
        }
        let meta = Meta(session_id: folder.lastPathComponent, duration_ns: max(receipt, Int64(elapsed * 1e9)), status: status.rawValue)
        try JSONEncoder().encode(meta).write(to: folder.appendingPathComponent("session.json"), options: .atomic)
    }

    func saveProgress() throws { if !closed { try checkpoint(.interrupted) } }

    func finish(_ status: Status, reason: String) throws {
        guard !closed else { return }
        pose(Self.now, reason: reason, stopped: true)
        defer {
            closed = true
            for file in handles.values { try? file.close() }
        }
        try checkpoint(status)
    }
}
