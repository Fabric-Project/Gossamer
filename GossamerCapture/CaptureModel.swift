import AVFoundation
import GossamerCapture
import GossamerCore
import Observation
import UIKit

/// What the window shows and what its buttons do.
@MainActor @Observable final class CaptureModel
{
    var mode = Mode.splat
    {
        didSet
        {
            if mode == .splat, part != .alone
            {
                take(part: .alone)
            }
        }
    }
    private(set) var part = Part.alone
    private(set) var activity = Activity.starting
    private(set) var cameras: CameraRig.Description?
    private(set) var settings = RigSettings()
    /// Something to know, such as that the phone is hot
    private(set) var note: String?
    /// The last thing that went wrong
    var problem: String?
    private(set) var leaders: [MultipeerLink.Leader] = []
    private(set) var joined: MultipeerLink.Leader?
    private(set) var phones: [(id: String, status: RigStatus)] = []
    private(set) var clockError: Int64?
    /// See `Rig.State.hasTake`.
    private(set) var hasTake = false
    private(set) var takes: [Saved] = []
    /// Made on this phone. They stay when their movie is deleted.
    private(set) var splats: [Saved] = []
    /// What splats are made with. Stays the same from one to the next.
    var splatOptions = SplatOptions()
    /// A movie that was just recorded in 3D mode, to make a splat of
    var fresh: Saved?

    /// Whether LiDAR's distances are drawn over the picture
    var showsDepth = UserDefaults.standard.bool(forKey: "showsDepth")
    {
        didSet
        {
            UserDefaults.standard.set(showsDepth, forKey: "showsDepth")
            recorder.showDepth(showsDepth)
            if !showsDepth
            {
                depth = nil
            }
        }
    }
    private(set) var depth: CGImage?
    /// Where the phone was during this take, every tenth of a second or so
    private(set) var way: [PoseSample] = []
    /// Where it is
    private(set) var pose: PoseSample?

    /// How this phone is called for the others. iOS only tells apps "iPhone".
    var name: String
    {
        didSet
        {
            UserDefaults.standard.set(name, forKey: "name")
            if part != .alone
            {
                take(part: part)
            }
        }
    }

    let camera = CameraRig()
    private let id: UUID
    @ObservationIgnored private lazy var recorder = TakeRecorder(camera)
    @ObservationIgnored private var rig: Rig?
    @ObservationIgnored private var link: MultipeerLink?
    @ObservationIgnored private var pulse: Timer?
    @ObservationIgnored private var dropped = 0
    @ObservationIgnored private var lastTake: UUID?

    static let folder = URL.documentsDirectory.appending(path: "Takes")

    init()
    {
        let store = UserDefaults.standard
        id = store.string(forKey: "phone").flatMap(UUID.init) ?? UUID()
        store.set(id.uuidString, forKey: "phone")
        name = store.string(forKey: "name") ?? UIDevice.current.name
        refresh()
        UIDevice.current.isBatteryMonitoringEnabled = true
    }

    // MARK: Cameras

    var isBusy: Bool
    {
        switch activity
        {
        case .armed, .recording, .saving: true
        default: false
        }
    }
    var canRecord: Bool { activity == .ready && part != .following && !hasTake }

    func start() async
    {
        _ = await CameraRig.askForAccess()
        #if DEBUG // To find out how near LiDAR can measure, see `DepthProbe`
            if ProcessInfo.processInfo.environment["GOSSAMER_DEPTH"] != nil
            {
                await Task.detached { DepthProbe.run() }.value
            }
        #endif
        recorder.report = { [weak self] event in Task { @MainActor in self?.heard(event) } }
        recorder.sawDepth = { [weak self] image in
            nonisolated(unsafe) let image = image
            Task { @MainActor in if self?.showsDepth == true { self?.depth = image } }
        }
        recorder.moved = { [weak self] pose in Task { @MainActor in self?.moved(pose) } }
        recorder.showDepth(showsDepth)
        camera.trouble = { [weak self] text, isOver in
            Task { @MainActor in
                self?.note = text
                if isOver
                {
                    self?.recorder.stop()
                }
            }
        }
        await recorder.warmUp()
        take(part: part)
        await startCameras()
        #if DEBUG // To test on a phone from a Mac: makes a splat of the latest take
            if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] != nil
            {
                fresh = takes.first
                print("[splat] \(takes.first?.url.lastPathComponent ?? "no take")")
            }
        #endif
        #if DEBUG // Records for as many seconds, then prints what happened.
            if let seconds = ProcessInfo.processInfo.environment["GOSSAMER_RECORD"].flatMap(Double.init)
            {
                mode = .moving // Or it would make a splat right away
                Task {
                    try? await Task.sleep(for: .seconds(4))
                    press()
                    try? await Task.sleep(for: .seconds(seconds))
                    press()
                }
            }
        #endif
        pulse = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in Task { @MainActor in self?.tellStatus() } }
    }

    private func startCameras() async
    {
        activity = .starting
        do
        {
            cameras = try await camera.start(settings)
            activity = .ready
        }
        catch
        {
            activity = .unavailable(error.localizedDescription)
        }
        tellStatus()
    }

    /// While a splat is made, the cameras would only take memory and heat.
    func pauseCameras(_ isPaused: Bool)
    {
        if isPaused
        {
            camera.stop()
        }
        else
        {
            Task { await startCameras() }
        }
    }

    func change(_ settings: RigSettings)
    {
        guard settings != self.settings, !isBusy, part != .following else
        {
            return
        }
        rig?.change(settings)
    }

    // MARK: Other phones

    func take(part: Part)
    {
        rig?.stop()
        link?.stop()
        self.part = part
        leaders = []
        joined = nil
        phones = []
        clockError = nil
        link = nil
        hasTake = false
        if part != .alone
        {
            let link = MultipeerLink(role: part == .leading ? .main : .follower, name: name, phone: id)
            link.found = { [weak self] found in Task { @MainActor in self?.leaders = found } }
            self.link = link
        }
        let rig = Rig(role: part == .following ? .follower : .main, link: link ?? NoLink(), status: status)
        rig.takeChanged = { [weak self, camera, recorder] take in
            guard let take else
            {
                recorder.stop()
                return
            }
            let turns = camera.quarterTurns // Waits for the cameras' setup, so not in the main thread
            Task { @MainActor in self?.follow(take, turns) }
        }
        rig.settingsChanged = { [weak self] new in Task { @MainActor in await self?.use(new) } }
        rig.stateChanged = { [weak self, weak rig] state in
            Task { @MainActor in
                guard let self, let rig, self.rig === rig else
                {
                    return
                } // From before the phone's part changed
                self.phones = state.phones.map { ($0.key, $0.value) }.sorted { $0.id < $1.id }
                self.clockError = state.clockError
                self.hasTake = state.hasTake
            }
        }
        self.rig = rig
        rig.start()
        if part != .following
        {
            rig.change(settings)
        }
        link?.start()
    }

    func join(_ leader: MultipeerLink.Leader)
    {
        joined = leader
        link?.join(leader)
    }

    private func use(_ new: RigSettings) async
    {
        guard new != settings else
        {
            return
        }
        settings = new
        if !isBusy
        {
            await startCameras()
        }
    }

    private var status: RigStatus
    {
        var status = RigStatus(name: name)
        status.activity =
            switch activity
            {
            case .starting: .preparing
            case .ready: .ready
            case .armed: .armed
            case .recording: .recording
            case .saving: .saving
            case .unavailable: .failed
            }
        status.take = lastTake
        status.freeBytes =
            (try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0
        status.battery = UIDevice.current.batteryLevel >= 0 ? UIDevice.current.batteryLevel : nil
        status.droppedFrames = dropped
        if case .unavailable(let reason) = activity
        {
            status.note = reason
        }
        else
        {
            status.note = note
        }
        return status
    }

    private func tellStatus()
    {
        rig?.update(status)
    }

    // MARK: Takes

    /// Starts or ends a take, on all phones if this one leads.
    func press()
    {
        if case .recording = activity
        {
            if part == .following
            {
                recorder.stop()
            }
            else
            {
                rig?.endTake()
            }
        }
        else if canRecord
        {
            problem = nil
            rig?.record()
        }
    }

    private func follow(_ take: Rig.LocalTake, _ turns: Int)
    {
        guard let cameras, let rig else
        {
            return
        }
        lastTake = take.take.id
        recorder.follow(
            take, cameras, .init(id: id, name: name, model: Self.model, isMain: part != .following), quarterTurns: turns, to: Self.folder
        ) { rig.shared(at: $0) }
    }

    private func moved(_ pose: PoseSample)
    {
        if pose.stretch != self.pose?.stretch
        {
            way = []
        }
        if way.last.map({ pose.time - $0.time > 0.1 }) ?? true
        {
            way.append(pose)
        }
        self.pose = pose
    }

    private func heard(_ event: TakeRecorder.Event)
    {
        switch event
        {
        case .armed:
            activity = .armed
            way = []
            pose = nil
            UIApplication.shared.isIdleTimerDisabled = true
        case .recording: activity = .recording(since: Date())
        case .saved(let url, let dropped):
            activity = .ready
            self.dropped = dropped
            endedHere()
            if dropped > 0
            {
                problem = "\(dropped) frames were lost, because this iPhone couldn't keep up."
            }
            refresh()
            if mode == .splat
            {
                fresh = takes.first { $0.url.lastPathComponent == url.lastPathComponent }
            }
        case .failed(let reason):
            activity = cameras == nil ? .unavailable(reason) : .ready
            problem = reason
            endedHere()
        }
        tellStatus()
    }

    /// This phone's recording is over, on purpose or not. If this phone leads, so is the take: nothing else would end it for the others,
    /// and the next one could never start.
    private func endedHere()
    {
        UIApplication.shared.isIdleTimerDisabled = part != .alone
        if part != .following
        {
            rig?.endTake()
        }
    }

    func refresh()
    {
        let files =
            (try? FileManager.default.contentsOfDirectory(at: Self.folder, includingPropertiesForKeys: [.fileSizeKey, .creationDateKey]))
            ?? []
        let saved = files.filter { ["mov", "ply"].contains($0.pathExtension) }.compactMap { url -> Saved? in
            guard let values = try? url.resourceValues(forKeys: [.fileSizeKey, .creationDateKey]) else
            {
                return nil
            }
            return Saved(url: url, date: values.creationDate ?? .distantPast, bytes: Int64(values.fileSize ?? 0))
        }.sorted { $0.date > $1.date }
        takes = saved.filter { !$0.isSplat }
        splats = saved.filter(\.isSplat)
    }

    /// Where the picture of a splat is kept, out of sight of the Files app
    static func picture(of splat: URL) -> URL
    {
        let folder = URL.applicationSupportDirectory.appending(path: "Pictures")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder.appending(path: splat.deletingPathExtension().lastPathComponent + ".png")
    }

    func delete(_ take: Saved)
    {
        try? FileManager.default.removeItem(at: take.url)
        if take.isSplat
        {
            try? FileManager.default.removeItem(at: Self.picture(of: take.url))
        }
        refresh()
    }

    /// Such as "iPhone17,1"
    private static let model: String = {
        var system = utsname()
        uname(&system)
        return withUnsafeBytes(of: &system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }()
}
