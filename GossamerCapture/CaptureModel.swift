import AVFoundation
import Combine
import GossamerCapture
import GossamerCore
import UIKit
import Network
import os

/// What the window shows and what its buttons do.
@MainActor final class CaptureModel: ObservableObject
{
    /// Whether this iPhone can. Older ones record for a Mac.
    static let makesSplats = if #available(iOS 18, *) { true } else { false }

    @Published private(set) var part = Part.alone { didSet { updateScanner() } }
    @Published private(set) var activity = Activity.starting
    {
        didSet { updateScreenLock(); updateScanner() }
    }
    @Published private(set) var cameras: CameraRig.Description?
    @Published private(set) var settings = RigSettings()
    /// What this phone focuses on and exposes for, or nil while its cameras follow the scene. In a session, the phone that leads decides for all.
    @Published private(set) var aim: Aim?
    /// Whether its cameras have yet to settle on that
    @Published private(set) var isAiming = false
    /// Where someone tapped, in points of the preview
    @Published private(set) var tapped: CGPoint?
    /// Whether a take waits for all to have settled
    @Published private(set) var isAwaitingFocus = false
    /// Something to know, such as that the phone is hot
    @Published private(set) var note: String?
    /// The last thing that went wrong
    @Published var problem: String?
    @Published private(set) var leaders: [MultipeerLink.Leader] = []
    @Published private(set) var joined: MultipeerLink.Leader?
    /// What this phone invites others to, if it leads
    @Published private(set) var session: MultipeerLink.Session?
    /// News of other phones, for a few seconds
    @Published private(set) var notice: String?
    @Published private(set) var phones: [(id: String, status: RigStatus)] = []
    @Published private(set) var clockError: Int64?
    /// See `Rig.State.hasTake`.
    @Published private(set) var hasTake = false
    @Published private(set) var takes: [Saved] = []
    /// Made on this phone. They stay when their movie is deleted.
    @Published private(set) var splats: [Saved] = []
    /// What splats are made with. Stays the same from one to the next.
    @Published var splatOptions = SplatOptions()
    /// Whether the Camera Roll covers the cameras, which rest meanwhile
    @Published var showsCameraRoll = false
    {
        didSet
        {
            if showsCameraRoll != oldValue
            {
                pauseCameras(showsCameraRoll)
                updateScreenLock()
            }
        }
    }
    /// Whether a splat is being made, which stops when the phone locks
    @Published var isMakingSplat = false
    {
        didSet { updateScreenLock() }
    }
    /// What is open in the Camera Roll
    @Published var opened: Saved?
    /// The take that this phone records, if it is one of a session
    @Published private(set) var currentTake: Take.Label?

    /// Whether LiDAR's distances are drawn over the picture too
    @Published var showsDepth = UserDefaults.standard.bool(forKey: "showsDepth")
    {
        didSet { UserDefaults.standard.set(showsDepth, forKey: "showsDepth") }
    }

    /// How this phone is called for the others, and in the names of its movies
    @Published var name: String
    {
        didSet
        {
            UserDefaults.standard.set(name, forKey: "name")
            if part != .alone, name != oldValue
            {
                connect()
            }
        }
    }

    let live = LiveSight()
    let camera = CameraRig()
    private let id: UUID
    private lazy var recorder = TakeRecorder(camera)
    private var rig: Rig?
    private var link: MultipeerLink?
    private var pulse: Timer?
    private var dropped = 0
    private var freeBytes = CaptureModel.measureFreeBytes()
    private var lastTake: UUID?
    /// What the take is called that this phone was told to record last
    private var followed: Take.Label?
    private let counter = TakeCounter()
    private var attendance = Attendance()
    /// Sessions that this phone doesn't want to be asked about again
    @Published private var declined: Set<String> = []

    static let folder = URL.documentsDirectory.appending(path: "Takes")

    init()
    {
        let store = UserDefaults.standard
        id = store.string(forKey: "phone").flatMap(UUID.init) ?? UUID()
        store.set(id.uuidString, forKey: "phone")
        name = store.string(forKey: "name") ?? Self.ownName(id)
        refresh()
        UIDevice.current.isBatteryMonitoringEnabled = true
    }

    // MARK: Sending this session

    @Published var allowsTransfer = false
    {
        didSet
        {
            transferStatus = nil
            tellStatus()
        }
    }
    var participatingPhones: Int
    {
        guard let activeShoot else { return 0 }
        return phones.count { $0.status.sharesShoot == activeShoot }
    }
    var followersSaving: Bool
    {
        phones.contains { $0.status.sharesShoot == activeShoot && [.armed, .recording, .saving].contains($0.status.activity) }
    }
    var transferring: Bool { sending || phones.contains { $0.status.isSending == true } }
    private var recordingShoot: UUID?
    @Published private(set) var transferStatus: String?
    @Published private(set) var sending = false { didSet { updateScreenLock() } }
    private var transfer: Task<Void, Never>?
    private var request: UUID?
    private var recordings: [ShootMovie] = []
    var recordingCount: Int
    {
        let saved = Set(takes.map(\.url.lastPathComponent))
        return recordings.count { saved.contains($0.url.lastPathComponent) }
    }
    private var activeShoot: UUID? { (session ?? joined?.session).flatMap { UUID(uuidString: $0.id) } }

    private func resetTransfer()
    {
        cancelTransfer()
        recordings.removeAll()
        transferStatus = nil
        allowsTransfer = false
    }

    private var receiverBrowser: NWBrowser?
    @Published private(set) var receivers: [String] = [] { didSet { updateScanner() } }
    @Published private(set) var pairedMac: String? { didSet { updateScanner() } }
    @Published private(set) var pairingIssue: String?
    @Published private(set) var pairing: Task<Void, Never>? { didSet { updateScanner() } }
    private var pairedCode: String?

    var scanReceiver: String? { didSet { updateScanner() } }
    @Published private(set) var detectedMac: String?
    private var detectedCode: String?
    private var scanningFor: String?

    private func updateScanner()
    {
        let candidate = receivers.count == 1 ? receivers.first : scanReceiver.flatMap { receivers.contains($0) ? $0 : nil }
        let enabled = activity == .ready && part != .following && pairedMac == nil && pairing == nil
        let target = enabled ? candidate : nil
        guard target != scanningFor else { return }
        scanningFor = target
        detectedMac = nil
        detectedCode = nil
        guard let target else { recorder.scanPairingCodes(nil); return }
        recorder.scanPairingCodes { [weak self] code in
            Task { @MainActor in
                guard let self, self.scanningFor == target, self.detectedCode != code else { return }
                self.detectedCode = code
                self.detectedMac = target
            }
        }
    }

    func pairDetectedMac()
    {
        guard let detectedMac, let detectedCode else { return }
        pair(detectedMac, code: detectedCode)
    }

    var macStatus: String?
    {
        if sending { return "Sending to Mac" }
        guard part != .following else { return nil }
        if let pairedMac { return seesPairedMac ? "Paired · \(pairedMac)" : "Looking for \(pairedMac)…" }
        if pairing != nil { return "Pairing…" }
        return receivers.isEmpty ? nil : "Mac available"
    }

    /// The Mac drops out of sight while this phone sleeps, or if the network does. The pairing stays, for its code is good until the Mac stops receiving.
    var seesPairedMac: Bool { pairedMac.map(receivers.contains) ?? false }

    /// After the app was in the background, where iOS may end the search without a word
    func browseReceiversAgain()
    {
        guard let old = receiverBrowser else
        {
            return
        }
        receiverBrowser = nil
        old.cancel()
        browseReceivers()
    }

    func browseReceivers()
    {
        guard receiverBrowser == nil else { return }
        let parameters = NWParameters.tcp
        parameters.includePeerToPeer = true
        let browser = NWBrowser(for: .bonjour(type: ShootTransfer.service, domain: "local."), using: parameters)
        browser.browseResultsChangedHandler = { [weak self, weak browser] results, _ in
            let names: Set<String> = Set(results.compactMap { result in
                if case .service(let name, _, _, _) = result.endpoint { return name }
                return nil
            })
            Task { @MainActor in
                guard let self, let browser, self.receiverBrowser === browser else { return }
                let newlyAvailable = names.subtracting(self.receivers)
                self.receivers = names.sorted()
                if let name = newlyAvailable.sorted().first, self.part != .following,
                   self.pairedMac == nil, !self.isBusy, self.notice == nil
                {
                    self.tell(self.receivers.count == 1 ? "Point the camera at the QR code on \(name)." : "Choose a Mac in Camera Roll.")
                }
            }
        }
        browser.stateUpdateHandler = { [weak self, weak browser] state in
            if case .failed(let error) = state
            {
                Task { @MainActor in
                    guard let self, let browser, self.receiverBrowser === browser else { return }
                    self.receivers = []
                    self.receiverBrowser = nil
                    self.pairingIssue = error.localizedDescription
                    try? await Task.sleep(for: .seconds(2))
                    self.browseReceivers()
                }
            }
        }
        pairingIssue = nil
        receiverBrowser = browser
        browser.start(queue: .main)
    }

    func unpair()
    {
        pairing?.cancel()
        pairing = nil
        pairedMac = nil
        pairedCode = nil
        pairingIssue = nil
    }

    func pair(_ receiver: String, code: String)
    {
        guard receivers.contains(receiver), !transferring, part != .following else { return }
        unpair()
        pairing = Task { [weak self] in
            do
            {
                let endpoint = NWEndpoint.service(name: receiver, type: ShootTransfer.service, domain: "local.", interface: nil)
                try await ShootTransfer.pair(to: endpoint, code: code)
                guard !Task.isCancelled, let self else { return }
                if self.receivers.contains(receiver)
                {
                    self.pairedMac = receiver
                    self.pairedCode = code
                }
            }
            catch
            {
                guard !Task.isCancelled else { return }
                self?.pairingIssue = "Couldn’t pair. Check the Mac and its current code."
                if self?.showsCameraRoll == false { self?.tell("Pairing failed. Check the Mac’s code.") }
            }
            self?.pairing = nil
        }
    }

    func sendShoot()
    {
        guard let receiver = pairedMac, let code = pairedCode, seesPairedMac else { return }
        guard part == .leading, let shoot = activeShoot, !transferring, !followersSaving, !isBusy, !hasTake else { return }
        let command = ShootCommand.send(shoot: shoot, receiver: receiver, code: code, sessionName: session?.name)
        Logger(subsystem: "graphics.fabric.gossamer", category: "ingest")
            .info("[ingest] Requesting transfer from \(self.participatingPhones) of \(self.phones.count) connected followers")
        rig?.broadcast(command)
        handle(command)
    }

    func cancelTransfer()
    {
        if part == .leading, transferStatus != nil { rig?.broadcast(.cancel) }
        request = nil
        transfer?.cancel()
        transfer = nil
        sending = false
        if transferStatus != nil { updateTransfer("Cancelled") }
    }

    private func updateTransfer(_ message: String)
    {
        transferStatus = message
        tellStatus()
    }

    private func handle(_ command: ShootCommand)
    {
        guard case .send(let shoot, let receiver, let code, let sessionName) = command else { cancelTransfer(); return }
        if part == .following
        {
            Logger(subsystem: "graphics.fabric.gossamer", category: "ingest")
                .info("[ingest] Follower received request. Session matches \(shoot == self.activeShoot), allowed \(self.allowsTransfer), busy \(self.isBusy), recordings \(self.recordings.count)")
        }
        guard shoot == activeShoot, !sending else { return }
        guard part == .leading || allowsTransfer else { updateTransfer("Permission needed in Session"); return }
        guard !isBusy, !isMakingSplat else { updateTransfer("Busy. Try again later."); return }
        let movies = recordings.filter { FileManager.default.fileExists(atPath: $0.url.path) }
        guard !movies.isEmpty else { updateTransfer("No recordings in this session"); return }
        let token = UUID()
        request = token
        sending = true
        updateTransfer("Sending to \(receiver)…")
        transfer = Task { [weak self, id, name] in
            let result: String
            do
            {
                try await ShootTransfer.send(
                    movies, shoot: shoot, phone: id, name: name, sessionName: sessionName,
                    to: .service(name: receiver, type: ShootTransfer.service, domain: "local.", interface: nil), code: code
                ) { [weak self] message in
                    Task { @MainActor in
                        if let self, self.request == token { self.updateTransfer(message) }
                    }
                }
                result = "Verified \(movies.count) recordings on \(receiver)"
            }
            catch
            {
                let failure = error as NSError
                Logger(subsystem: "graphics.fabric.gossamer", category: "ingest")
                    .error("[ingest] Send failed: \(failure.domain, privacy: .public) \(failure.code)")
                result = "Transfer failed. \(error.localizedDescription)"
            }
            guard let self, self.request == token else { return }
            self.request = nil
            self.transfer = nil
            self.sending = false
            self.updateTransfer(result)
        }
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
    var canRecord: Bool { canAim && !transferring }

    func start() async
    {
        _ = await CameraRig.askForAccess()
        #if DEBUG // To find out how near LiDAR can measure, see `DepthProbe`
            if ProcessInfo.processInfo.environment["GOSSAMER_DEPTH"] != nil
            {
                await Task.detached { DepthProbe.run() }.value
            }
            if ProcessInfo.processInfo.environment["GOSSAMER_FORMATS"] != nil // Which picture sizes it can record, see `FormatProbe`
            {
                await Task.detached { FormatProbe.run() }.value
            }
        #endif
        recorder.report = { [weak self] event in Task { @MainActor in self?.heard(event) } }
        recorder.sawDepth = { [weak self] image in
            nonisolated(unsafe) let image = image
            Task { @MainActor in self?.live.depth = image }
        }
        recorder.moved = { [weak self] pose in Task { @MainActor in self?.live.moved(pose) } }
        recorder.showDepth(true)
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
        #if DEBUG
            settings = RigSettings.tests.first ?? settings
        #endif
        connect()
        browseReceivers()
        await startCameras()
        #if DEBUG // To test on a phone from a Mac: makes a splat of the latest take
            if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] != nil
            {
                showsCameraRoll = true
                opened = takes.first
                print("[splat] \(takes.first?.url.lastPathComponent ?? "no take")")
            }
        #endif
        #if DEBUG
            Task {
                for next in RigSettings.tests.dropFirst()
                {
                    try? await Task.sleep(for: .seconds(6))
                    change(next)
                }
            }
        #endif
        #if DEBUG // Records for as many seconds, then prints what happened.
            if let seconds = ProcessInfo.processInfo.environment["GOSSAMER_RECORD"].flatMap(Double.init)
            {
                Task {
                    try? await Task.sleep(for: .seconds(4))
                    press()
                    try? await Task.sleep(for: .seconds(seconds))
                    press()
                }
            }
        #endif
        pulse = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in Task { @MainActor in await self?.beat() } }
    }

    private func startCameras() async
    {
        guard !showsCameraRoll else
        {
            return
        }
        activity = .starting
        do
        {
            cameras = try await camera.start(settings)
            activity = .ready
            focus()
        }
        catch
        {
            activity = .unavailable(error.localizedDescription)
        }
        if showsCameraRoll // Opened while the cameras started
        {
            pauseCameras(true)
        }
        tellStatus()
    }

    /// Behind the Camera Roll, and while a splat is made there, the cameras would only take memory and heat.
    private func pauseCameras(_ isPaused: Bool)
    {
        if isPaused
        {
            camera.stop()
            live.depth = nil
            activity = .paused
            tellStatus()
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

    // MARK: Focus and exposure

    /// The longest that a take waits. Phones that see nothing sharp give up after 3 s.
    private static let longestWait = 4.0
    /// Where `tapped` is in the main camera's picture. Followers aim at the middle of theirs.
    private var place = CGPoint(x: 0.5, y: 0.5)
    /// Counts what the cameras were asked to do, to tell the last answer from older ones
    private var asked = 0
    /// Whether `aim` changed during a take, which cameras hear of afterwards
    private var hasNewAim = false

    var canAim: Bool { activity == .ready && part != .following && !hasTake && !isAwaitingFocus }

    /// Focuses and exposes for what is at that point of the preview. Phones that follow do so for the middle of their pictures.
    func aim(at point: CGPoint)
    {
        guard canAim else
        {
            return
        }
        tapped = point
        place = camera.place(ofPreview: point)
        aim = Aim(bias: aim?.bias ?? 0)
        focus()
        shareAim()
    }

    /// Changes only this phone, until `shareAim` tells the others.
    func expose(bias: Float)
    {
        guard canAim, let old = aim, old.bias != bias else
        {
            return
        }
        aim = Aim(id: old.id, bias: bias)
        expose()
    }

    func shareAim()
    {
        rig?.aim(aim)
    }

    /// Lets the cameras of all phones follow the scene again.
    func stopAiming()
    {
        guard canAim else
        {
            return
        }
        forgetAim()
        shareAim()
    }

    private func forgetAim()
    {
        aim = nil
        tapped = nil
        place = CGPoint(x: 0.5, y: 0.5)
        focus()
    }

    /// What the phone that leads wants
    private func use(_ new: Aim?)
    {
        guard part == .following, new != aim else
        {
            return
        }
        let isSamePlace = new != nil && new?.id == aim?.id
        aim = new
        if isSamePlace, activity == .ready
        {
            expose()
        }
        else
        {
            focus()
        }
    }

    /// Has the cameras do what `aim` says. If they rest or record, they are asked again once they are ready.
    private func focus()
    {
        hasNewAim = activity != .ready
        guard !hasNewAim else
        {
            return
        }
        guard let aim else
        {
            asked += 1
            isAiming = false
            camera.followScene()
            tellAim()
            return
        }
        isAiming = true
        tellAim()
        camera.aim(at: place, bias: aim.bias, settled())
    }

    private func expose()
    {
        guard let aim else
        {
            return
        }
        isAiming = true
        tellAim()
        camera.expose(bias: aim.bias, settled())
    }

    private func settled() -> @Sendable () -> Void
    {
        asked += 1
        return { [weak self, asked] in
            Task { @MainActor in
                if let self, self.asked == asked
                {
                    self.isAiming = false
                    self.tellAim()
                }
            }
        }
    }

    /// The phone that leads waits for this. Its own status can wait for the next pulse.
    private func tellAim()
    {
        if part == .following
        {
            tellStatus()
        }
    }

    private var isSettled: Bool { !isAiming && !phones.contains { $0.status.isSettling(for: aim) } }

    private func awaitFocus() async
    {
        isAwaitingFocus = true
        defer { isAwaitingFocus = false }
        let latest = Date().addingTimeInterval(Self.longestWait)
        while !isSettled, Date() < latest
        {
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    // MARK: Other phones

    /// The session to ask about, unless this phone is in one already
    var invitation: MultipeerLink.Leader?
    {
        guard !isBusy, part != .leading, phones.isEmpty, !leaders.contains(where: { $0.id == joined?.id }) else
        {
            return nil
        }
        return leaders.first { !declined.contains($0.session.id) }
    }

    /// What the next take of the session is called
    var nextTake: Take.Label? { session.map { counter.next(in: $0.name) } }

    /// Invites the phones nearby to record along with this one.
    func lead(_ name: String)
    {
        resetTransfer()
        SessionName.remember(name)
        part = .leading
        joined = nil
        session = MultipeerLink.Session(name: name, id: UUID().uuidString)
        connect()
    }

    func renameSession(_ name: String)
    {
        guard let old = session, old.name != name else
        {
            return
        }
        SessionName.remember(name)
        let new = MultipeerLink.Session(name: name, id: old.id)
        session = new
        link?.rename(new)
    }

    func join(_ leader: MultipeerLink.Leader, allowTransfer: Bool = false)
    {
        resetTransfer()
        forgetAim() // The other phone decides now.
        part = .following
        joined = leader
        session = nil
        connect()
        allowsTransfer = allowTransfer
    }

    func decline(_ leader: MultipeerLink.Leader)
    {
        declined.insert(leader.session.id)
    }

    func leaveSession()
    {
        resetTransfer()
        joined.map(decline) // Or it would ask right away.
        if part == .following
        {
            forgetAim()
        }
        part = .alone
        joined = nil
        session = nil
        connect()
    }

    /// Starts over with the other phones, as this one's part wants it. On its own, it still looks for sessions to join.
    private func connect()
    {
        rig?.stop()
        link?.stop()
        leaders = []
        phones = []
        attendance = Attendance()
        clockError = nil
        hasTake = false
        let link = MultipeerLink(role: part == .leading ? .main : .follower, name: name, phone: id, session: session)
        link.found = { [weak self, weak link] found in
            Task { @MainActor in
                if let self, let link, self.link === link
                {
                    self.found(found)
                }
            }
        }
        self.link = link
        let rig = makeRig(part == .alone ? NoLink() : link)
        self.rig = rig
        rig.start()
        if part != .following
        {
            rig.change(settings)
            rig.aim(aim)
        }
        link.start()
        joined.map(link.join)
    }

    private func found(_ leaders: [MultipeerLink.Leader])
    {
        self.leaders = leaders
        if let renamed = leaders.first(where: { $0.id == joined?.id })
        {
            if renamed.session.id != joined?.session.id { resetTransfer() }
            joined = renamed
        }
    }

    private func makeRig(_ link: any RigLink) -> Rig
    {
        let rig = Rig(role: part == .following ? .follower : .main, link: link, status: status)
        rig.shootCommand = { [weak self, weak rig] command in
            Task { @MainActor in
                if let self, let rig, self.rig === rig, self.part == .following { self.handle(command) }
            }
        }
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
        rig.aimChanged = { [weak self, weak rig] new in
            Task { @MainActor in
                if let self, let rig, self.rig === rig
                {
                    self.use(new)
                }
            }
        }
        rig.stateChanged = { [weak self, weak rig] state in
            Task { @MainActor in
                if let self, let rig, self.rig === rig // Not from before the phone's part changed
                {
                    self.use(state)
                }
            }
        }
        return rig
    }

    private func use(_ state: Rig.State)
    {
        phones = state.phones.map { ($0.key, $0.value) }.sorted { $0.id < $1.id }
        clockError = state.clockError
        hasTake = state.hasTake
        guard part == .leading else
        {
            return
        }
        for change in attendance.update(state.phones)
        {
            switch change
            {
            case .joined(let name): tell("\(name) joined and is in step.")
            case .left(let name): tell("\(name) left.")
            }
        }
    }

    /// Shows it for a few seconds.
    private func tell(_ text: String)
    {
        notice = text
        UIAccessibility.post(notification: .announcement, argument: text)
        if !isBusy // The tap would shake a phone that films.
        {
            UINotificationFeedbackGenerator().notificationOccurred(.success)
        }
        Task {
            try? await Task.sleep(for: .seconds(4))
            if notice == text
            {
                notice = nil
            }
        }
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
            case .starting, .paused: .preparing
            case .ready: .ready
            case .armed: .armed
            case .recording: .recording
            case .saving: .saving
            case .unavailable: .failed
            }
        status.sharesShoot = part == .following && allowsTransfer ? activeShoot : nil
        status.isSending = sending
        status.transfer = transferStatus ?? (part == .following ? (allowsTransfer ? "Sharing allowed" : "Sharing off") : nil)
        status.take = lastTake
        status.aim = aim
        status.isAiming = isAiming
        status.freeBytes = freeBytes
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

    /// iOS takes many milliseconds to answer, too long for the main thread.
    nonisolated private static func measureFreeBytes() -> Int64
    {
        (try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0
    }

    private func beat() async
    {
        freeBytes = await Task.detached(priority: .utility) { Self.measureFreeBytes() }.value
        tellStatus()
    }

    private func tellStatus()
    {
        rig?.update(status)
    }

    // MARK: Takes

    /// What was recorded or made last
    var latest: Saved? { [takes.first, splats.first].compactMap { $0 }.max { $0.date < $1.date } }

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
            Task { await record() }
        }
    }

    private func record() async
    {
        await awaitFocus()
        if canRecord // The cameras may have stopped meanwhile.
        {
            rig?.record(as: nextTake)
        }
    }

    private func follow(_ take: Rig.LocalTake, _ turns: Int)
    {
        guard let cameras, let rig else
        {
            return
        }
        guard activity != .paused else
        {
            problem = "A take began while the Camera Roll was open, so this iPhone missed it."
            return
        }
        recordingShoot = activeShoot
        followed = take.take.label
        lastTake = take.take.id
        take.take.label.map(counter.heard)
        let phone = TakeRecorder.Phone(
            id: id, name: name, model: Self.model, isMain: part != .following, sharesName: phones.contains { $0.status.name == name })
        recorder.follow(take, cameras, phone, quarterTurns: turns, to: Self.folder) { rig.shared(at: $0) }
    }

    private func heard(_ event: TakeRecorder.Event)
    {
        switch event
        {
        case .armed:
            activity = .armed
            currentTake = followed
            live.forgetWay()
        case .recording: activity = .recording(since: Date())
        case .saved(let url, let dropped):
            if let lastTake, let currentTake, let recordingShoot, recordingShoot == activeShoot
            {
                recordings.append(ShootMovie(take: lastTake, number: currentTake.number, url: url))
            }
            activity = .ready
            self.dropped = dropped
            endedHere()
            if dropped > 0
            {
                problem = "\(dropped) frames were lost, because this iPhone couldn't keep up."
            }
            refresh()
        case .failed(let reason):
            activity = cameras == nil ? .unavailable(reason) : .ready
            problem = reason
            endedHere()
        }
        if hasNewAim
        {
            focus()
        }
        tellStatus()
    }

    /// This phone's recording is over, on purpose or not. If this phone leads, so is the take: nothing else would end it for the others,
    /// and the next one could never start.
    private func endedHere()
    {
        recordingShoot = nil
        currentTake = nil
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

    /// Where it is kept from where that picture looks at the splat
    static func viewpoint(of splat: URL) -> URL
    {
        picture(of: splat).deletingPathExtension().appendingPathExtension("json")
    }

    func delete(_ take: Saved)
    {
        try? FileManager.default.removeItem(at: take.url)
        if take.isSplat
        {
            try? FileManager.default.removeItem(at: Self.picture(of: take.url))
            try? FileManager.default.removeItem(at: Self.viewpoint(of: take.url))
        }
        refresh()
    }

    /// What people called the phone in its settings, if Apple lets this app know. Otherwise its model, with a number to tell two of a kind apart.
    private static func ownName(_ id: UUID) -> String
    {
        let name = UIDevice.current.name
        return name == "iPhone" ? "\(PhoneModel.title(model)) \(id.uuidString.prefix(4))" : name
    }

    /// Such as "iPhone17,1"
    private static let model: String = {
        var system = utsname()
        uname(&system)
        return withUnsafeBytes(of: &system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }()
}
