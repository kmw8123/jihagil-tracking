import SwiftUI

@main
struct JihagilApp: App {
    @StateObject private var recorder = Recorder()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            Dashboard(recorder: recorder)
                .preferredColorScheme(.light)
                .onChange(of: phase) { next in
                    if next == .background { recorder.leave() }
                    if next == .active { recorder.startIfReady() }
                }
                .onAppear {
                    #if DEBUG && targetEnvironment(simulator)
                    if ProcessInfo.processInfo.arguments.contains("-RecorderSmoke") {
                        DispatchQueue.global(qos: .userInitiated).async { smokeTest() }
                    }
                    #endif
                }
        }
    }
}

#if DEBUG && targetEnvironment(simulator)
private func smokeTest() {
    // Only on the simulator, with an explicit CI launch argument. No hardware requested.
    do {
        let log = try WalkLog()
        log.fix(measured: Date(), lat: 0, lon: 0, accuracy: 10)
        log.pose(WalkLog.now, reason: "initializing")
        for i in 1...610 {
            let stamp = log.start + Double(i) * 0.01
            let delay = stamp - WalkLog.now
            if delay > 0 { Thread.sleep(forTimeInterval: delay) }
            log.inertial("acc", stamp, 0, 9.80665 + 0.5 * sin(Double(i)/8), 0)
            log.inertial("gyro", stamp, 0, 0, 0)
            if i % 10 == 0 {
                log.inertial("baro", stamp, 1013)
                log.inertial("mag", stamp, 1, 2, 3)
            }
            if i % 4 == 0 {
                log.pose(stamp, values: [1, 2, 3 - Float(i)/100, 0, 0, 0, 1])
            }
        }
        try log.saveProgress()
        try log.finish(.complete, reason: "simulation")
    } catch { fatalError("Simulated write failed") }
}
#endif

private struct Dashboard: View {
    @ObservedObject var recorder: Recorder
    private let ink = Color(red: 0.055, green: 0.215, blue: 0.20)
    private let teal = Color(red: 0.0, green: 0.405, blue: 0.35)
    private let mint = Color(red: 0.80, green: 0.957, blue: 0.89)
    private let canvas = Color(red: 0.967, green: 0.968, blue: 0.945)
    private let amber = Color(red: 0.62, green: 0.32, blue: 0.05)
    private var running: Bool { recorder.active || recorder.waiting }
    private var accent: Color { recorder.active && !recorder.tracking ? amber : teal }
    private var timer: String {
        let t = recorder.elapsed
        return String(format: "%02d:%02d:%02d", t / 3600, t / 60 % 60, t % 60)
    }

    var body: some View {
        GeometryReader { proxy in
            let short = proxy.size.height < 680
            ScrollView(showsIndicators: false) {
                VStack(spacing: short ? 16 : 26) {
                    HStack(spacing: 10) {
                        Image(systemName: "point.topleft.down.to.point.bottomright.curvepath.fill")
                            .font(.title3.bold()).foregroundColor(mint)
                            .frame(width: 40,height: 40)
                            .background(teal, in: RoundedRectangle(cornerRadius: 13))
                        Text("지하길").font(.title2.bold())
                        Spacer()
                        Text("보행 기록").font(.subheadline.weight(.medium)).foregroundColor(ink.opacity(0.70))
                    }
                    Spacer(minLength: 0)
                    VStack(spacing: 14) {
                        ZStack {
                            Circle().fill(mint.opacity(0.40))
                            Circle().fill(mint).padding(10)
                            Circle().trim(from: 0, to: recorder.active ? CGFloat(recorder.elapsed % 60 + 1)/60 : 0)
                                .stroke(accent, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                                .rotationEffect(.degrees(-90))
                            Image(systemName: recorder.tracking ? "location.fill" : "figure.walk")
                                .font(.system(size: short ? 42 : 55, weight: .medium))
                                .foregroundColor(accent)
                        }
                        .frame(width: short ? 106 : 138, height: short ? 106 : 138)
                        .accessibilityHidden(true)
                        Text(timer)
                            .font(.system(size: short ? 51 : 60, weight: .semibold, design: .rounded))
                            .monospacedDigit().lineLimit(1).minimumScaleFactor(0.55)
                            .accessibilityLabel("기록 시간 " + timer)
                        HStack(spacing: 8) {
                            Circle().fill(accent).frame(width: 9,height: 9)
                            Text(recorder.status).font(.headline)
                        }
                        .foregroundColor(accent)
                        .padding(.horizontal,17).padding(.vertical,10)
                        .background(accent.opacity(0.09), in: Capsule())
                        Text(recorder.detail)
                            .font(.body).foregroundColor(ink.opacity(0.86))
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(minHeight: short ? 36 : 48, alignment: .top)
                    }
                    Spacer(minLength: 0)
                    VStack(spacing: 12) {
                        Text(recorder.note)
                            .font(.footnote).foregroundColor(ink.opacity(0.75))
                            .fixedSize(horizontal: false, vertical: true).padding(.bottom,3)
                        action("데이터 모으기", "record.circle", enabled: !running, handler: recorder.begin)
                        action("데이터 모으기 종료", "stop.fill", enabled: running, handler: recorder.stop)
                    }
                }
                .multilineTextAlignment(.center)
                .foregroundColor(ink)
                .padding(.horizontal,24).padding(.vertical,short ? 12 : 22)
                .frame(minHeight: proxy.size.height)
            }
        }
        .background(canvas.ignoresSafeArea())
    }

    private func action(_ title: String, _ icon: String, enabled: Bool, handler: @escaping () -> Void) -> some View {
        Button(action: handler) {
            Label(title, systemImage: icon)
                .font(.headline).frame(maxWidth: .infinity).padding(.vertical,19)
                .foregroundColor(enabled ? Color.white : ink.opacity(0.53))
                .background(enabled ? teal : ink.opacity(0.07), in: RoundedRectangle(cornerRadius: 19))
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
    }
}
