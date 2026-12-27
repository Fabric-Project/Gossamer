#if os(iOS)
import AVFoundation
import CoreMotion
import GossamerCore

/// Records what the cameras see during a take, along with sound, motion and the shared clock.
public final class TakeRecorder: @unchecked Sendable { // Everything happens on the cameras' queue.
    public enum Event: Sendable {
        case armed, recording
        case saved(URL, dropped: Int)
        case failed(String)
    }

    private let cameras: CameraRig
    private let motion = CMMotionManager(), motionQueue = OperationQueue()
    private var writer: CaptureWriter?
    private var take: Rig.LocalTake?
    private var ticker: DispatchSourceTimer?
    /// By the shared clock, see `Rig.shared`
    private var shared: (@Sendable (Int64) -> (nanoseconds: Int64, error: Int64)?)?
    private var hasStarted = false
    private var latest: [Int: LensSample] = [:]
    /// Called on the cameras' queue
    public var report: (@Sendable (Event) -> Void)?

    public init(_ cameras: CameraRig) {
        self.cameras = cameras
        motionQueue.underlyingQueue = cameras.queue
        cameras.queue.async { [self] in
            cameras.output = .init(video: { [unowned self] in video($0, $1) }, depth: { [unowned self] in writer?.addDepth($0, at: $1) }, sound: { [unowned self] in writer?.addSound($0) })
        }
    }

    /// Has the system load what a take needs, so that it doesn't stop the cameras later. Do it before they start.
    public func warmUp() async {
        let begun = hostNanoseconds()
        motion.startDeviceMotionUpdates()
        await CaptureWriter.warmUp()
        motion.stopDeviceMotionUpdates()
        CaptureLog.note(String(format: "warmed up in %.2f s", Double(hostNanoseconds() - begun) / 1e9))
    }

    public struct Phone: Sendable {
        public var id: UUID, name, model: String, isMain: Bool
        public init(id: UUID, name: String, model: String, isMain: Bool) { (self.id, self.name, self.model, self.isMain) = (id, name, model, isMain) }
    }

    /// Gets ready for a take, or learns when it ends. `quarterTurns` turn stored pixels upright.
    public func follow(_ new: Rig.LocalTake, _ cameras: CameraRig.Description, _ phone: Phone, quarterTurns: Int, to folder: URL,
                       shared: @escaping @Sendable (Int64) -> (nanoseconds: Int64, error: Int64)?) {
        self.cameras.queue.async { [self] in
            if let take, take.take.id == new.take.id {
                self.take = new
                if let stop = new.stop { end(at: stop) }
                return
            }
            guard take == nil, new.stop == nil else { return } // Over before this phone heard of it
            do {
                var lenses = cameras.lenses
                for i in lenses.indices { if let seen = latest[i], let focal = seen.focal { (lenses[i].focal, lenses[i].center) = (focal, seen.center) } }
                if let bend = self.cameras.bend, !lenses.isEmpty { (lenses[0].bendCenter, lenses[0].bend) = (bend.center, bend.shares) }
                var info = CaptureInfo(take: new.take.id, phone: phone.id, phoneName: phone.name, model: phone.model, isMain: phone.isMain, start: new.take.start, clockError: new.error,
                                       date: new.take.date, lenses: lenses)
                info.depthIsAbsolute = self.cameras.depthIsAbsolute
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                var setup = CaptureWriter.Setup(url: folder.appending(path: Self.fileName(info)), info: info, frameRate: cameras.frameRate, depth: cameras.depth, hasSound: cameras.hasSound,
                                                clock: self.cameras.clock, start: new.start)
                setup.quarterTurns = quarterTurns
                let asked = hostNanoseconds(), made = try CaptureWriter.ready(setup)
                CaptureLog.note(String(format: "writer ready in %.0f ms, movie starts %.0f ms after the take", Double(hostNanoseconds() - asked) / 1e6, Double(made.setup.start - new.start) / 1e6))
                writer = made
                (take, self.shared, hasStarted) = (new, shared, false)
                self.cameras.lock(true)
                startMotion()
                startTicking()
                report?(.armed)
            } catch {
                CaptureLog.note("no take: " + CaptureLog.describe(error))
                report?(.failed(CaptureLog.describe(error)))
            }
        }
    }

    /// Phones of one take sort together, and never have the same name.
    private static func fileName(_ info: CaptureInfo) -> String {
        let format = DateFormatter()
        (format.locale, format.dateFormat) = (Locale(identifier: "en_US_POSIX"), "yyyy-MM-dd HH-mm-ss")
        let name = info.phoneName.filter { $0.isLetter || $0.isNumber || $0 == " " || $0 == "-" }
        return "\(format.string(from: info.date)) \(name) \(info.phone.uuidString.prefix(4)).mov"
    }

    /// Ends the take now, whatever others do.
    public func stop() {
        cameras.queue.async { [self] in
            guard let take else { return }
            end(at: min(take.stop ?? .max, hostNanoseconds()))
            finish()
        }
    }

    private func end(at stop: Int64) {
        writer?.end(at: stop)
        // Depth or sound may never come again, if they had a break just now.
        let id = take?.take.id, wait = max(stop - hostNanoseconds(), 0) + 500_000_000
        cameras.queue.asyncAfter(deadline: .now() + .nanoseconds(Int(wait))) { [self] in if take?.take.id == id { finish() } }
    }

    private func video(_ sample: CMSampleBuffer, _ lens: Int) {
        let settings = CameraRig.lens(of: sample, number: lens)
        latest[lens] = settings
        guard let writer else { return }
        writer.addVideo(sample, lens: lens)
        writer.addLens(settings, at: CMSampleBufferGetPresentationTimeStamp(sample))
        if !hasStarted, writer.frames > 0 { hasStarted = true; report?(.recording) }
        if writer.isComplete || writer.error != nil { finish() }
    }

    private func finish() {
        guard let writer else { return }
        CaptureLog.note("ending the take: \(writer.summary)")
        let (url, dropped, isEmpty) = (writer.setup.url, writer.dropped, writer.frames == 0)
        (self.writer, take, shared) = (nil, nil, nil)
        motion.stopDeviceMotionUpdates()
        ticker?.cancel()
        ticker = nil
        cameras.lock(false)
        guard !isEmpty else {
            writer.cancel()
            try? FileManager.default.removeItem(at: url)
            report?(.failed(writer.error.map(CaptureLog.describe) ?? "The take ended before it began."))
            return
        }
        writer.finish { [report] error in
            CaptureLog.note("take ended: \(error.map(CaptureLog.describe) ?? "saved"), \(dropped) dropped")
            report?(error.map { .failed(CaptureLog.describe($0)) } ?? .saved(url, dropped: dropped))
        }
    }

    private func startMotion() {
        guard motion.isDeviceMotionAvailable else { return }
        motion.deviceMotionUpdateInterval = 0.01
        motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] found, _ in
            guard let found, let writer = self?.writer else { return }
            let r = found.rotationRate, a = found.userAcceleration, g = found.gravity, q = found.attitude.quaternion
            // Its times count from when the phone was switched on, like the host's clock.
            writer.addMotion(MotionSample(time: 0, turning: [Float(r.x), Float(r.y), Float(r.z)], acceleration: [Float(a.x), Float(a.y), Float(a.z)],
                                          gravity: [Float(g.x), Float(g.y), Float(g.z)], attitude: [Float(q.x), Float(q.y), Float(q.z), Float(q.w)]), at: Int64(found.timestamp * 1e9))
        }
    }

    private func startTicking() {
        let timer = DispatchSource.makeTimerSource(queue: cameras.queue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(500), leeway: .milliseconds(20))
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let now = hostNanoseconds()
            if let known = shared?(now) { writer?.addClock(shared: known.nanoseconds, error: known.error, at: now) }
        }
        ticker = timer
        timer.resume()
    }
}
#endif
