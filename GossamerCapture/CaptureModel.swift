import CryptoKit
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
    @Published private(set) var leaders: [NetworkRigLink.Leader] = []
    @Published private(set) var joined: NetworkRigLink.Leader?
    /// What this phone invites others to, if it leads
    @Published private(set) var session: NetworkRigLink.Session?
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
    private var link: NetworkRigLink?
    private var leadIdentity: Curve25519.KeyAgreement.PrivateKey?
    @Published private(set) var trustedLeads: [TrustedLead] = []
    {
        didSet { UserDefaults.standard.set(try? JSONEncoder().encode(trustedLeads), forKey: "trustedLeads") }
    }
    private var pulse: Timer?
    private var dropped = 0
    private var freeBytes = CaptureModel.measureFreeBytes()
    private var lastTake: UUID?
    /// What the take is called that this phone was told to record last
    private var followed: Take.Label?
    @Published private(set) var history: SessionHistory?
    private var pendingTrust: TrustedLead?
    @Published private(set) var checkingFiles = false
    @Published var storageIssue: String?
    var canChangeSession: Bool { !isBusy && !hasTake && !isAwaitingFocus && !transferring && !checkingFiles && !followersCleaning }
    var resumable: [SavedSession]
    {
        history?.sessions.filter { $0.leadID == id.uuidString && $0.id != activeShoot } ?? []
    }
    private var attendance = Attendance()
    /// Sessions that this phone doesn't want to be asked about again
    @Published private var declined: Set<String> = []
    {
        didSet { UserDefaults.standard.set(Array(declined), forKey: "skippedSessions") }
    }

    static let folder = URL.documentsDirectory.appending(path: "Takes")

    init()
    {
        let store = UserDefaults.standard
        id = store.string(forKey: "phone").flatMap(UUID.init) ?? UUID()
        store.set(id.uuidString, forKey: "phone")
        name = store.string(forKey: "name") ?? Self.ownName(id)
        if let data = store.data(forKey: "trustedLeads")
        {
            trustedLeads = (try? JSONDecoder().decode([TrustedLead].self, from: data)) ?? []
        }
        declined = Set(store.stringArray(forKey: "skippedSessions") ?? [])
        do { history = try SessionHistory(file: URL.applicationSupportDirectory.appending(path: "CaptureSessions.json")) }
        catch { problem = "Couldn’t open saved sessions. \(error.localizedDescription)" }
        do { rememberedMac = try MacPairing.load(from: .rememberedMac) }
        catch { pairingIssue = error.localizedDescription }
        refresh()
        UIDevice.current.isBatteryMonitoringEnabled = true
    }

    // MARK: Sending this session

    @Published var allowsCleanup = false
    {
        didSet
        {
            cleanupResult = nil
            renewCleanupAuthorization()
            tellStatus()
        }
    }
    private var cleanupAuthorization: UUID?
    @Published private(set) var cleanupResult: String?

    private func renewCleanupAuthorization()
    {
        cleanupAuthorization = allowsCleanup ? UUID() : nil
    }

    private var cleanupOffer: CleanupOffer?
    {
        guard part == .following, allowsCleanup, activity == .ready, !transferring, !isMakingSplat,
            let joined, phones.contains(where: { $0.id == joined.id }),
            let current = history?.active, current.belongs(to: joined.id, key: joined.publicKey),
            let group = sessionGroups.first(where: { $0.id == current.id }) else { return nil }
        return CleanupOffer(shoot: current.id, recordings: group.recordings, authorization: cleanupAuthorization)
    }

    var followersCleaning: Bool { part == .leading && phones.contains { $0.status.isCleaning == true } }

    func clearFollowers(_ confirmed: [String: CleanupOffer])
    {
        guard part == .leading, canChangeSession, let activeShoot else { return }
        for phone in phones
        {
            guard let offer = confirmed[phone.id], offer.shoot == activeShoot, offer == phone.status.cleanupOffer else { continue }
            rig?.broadcast(.clearVerified(phone: phone.id, offer: offer))
        }
    }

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
    var recordingCount: Int { sessionGroups.first { $0.id == activeShoot }?.files.count ?? 0 }
    var activeShoot: UUID? { history?.activeID }

    private func updateSession(_ change: (inout SavedSession) throws -> Void)
    {
        do { try history?.update(change) }
        catch { problem = "Couldn’t save the session. \(error.localizedDescription)" }
    }

    private func resetTransfer()
    {
        cancelTransfer()
        pendingTrust = nil
        allowsCleanup = false
        transferStatus = nil
        allowsTransfer = false
    }

    private var receiverBrowser: NWBrowser?
    @Published private(set) var receivers: [String] = [] { didSet { updateScanner() } }
    @Published private(set) var pairedMac: String? { didSet { updateScanner() } }
    @Published private(set) var pairingIssue: String?
    @Published private(set) var pairing: Task<Void, Never>? { didSet { updateScanner() } }
    private var pairedCode: String?
    private var advertisements: [String: MacAdvertisement] = [:]
    private var pairedAdvertisement: MacAdvertisement?
    private var retryAfter = ContinuousClock.now
    @Published private(set) var rememberedMac: MacPairing?
    @Published private(set) var currentPairing: MacPairing?

    func rememberMac()
    {
        guard let currentPairing else { return }
        do
        {
            try currentPairing.save(to: .rememberedMac)
            rememberedMac = currentPairing
            pairingIssue = nil
        }
        catch { pairingIssue = error.localizedDescription }
    }

    func forgetMac()
    {
        if pairing != nil { clearConnection() }
        do
        {
            try DeviceCredential.rememberedMac.forget()
            rememberedMac = nil
            pairingIssue = nil
        }
        catch { pairingIssue = error.localizedDescription }
    }

    private func reconnectMac()
    {
        guard part != .following, pairing == nil, pairedMac == nil, !transferring, !isBusy,
            ContinuousClock.now >= retryAfter, let rememberedMac,
            let target = advertisements.values.first(where: { $0.pairingID == rememberedMac.id })
        else { return }
        pair(target.name, code: rememberedMac.code, automatic: true)
    }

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

    /// An upload code belongs to a single run of Receive Shoot, even if the Bonjour name stays the same.
    var seesPairedMac: Bool { pairedMac.map { advertisements[$0] == pairedAdvertisement && pairedAdvertisement != nil } ?? false }

    /// After the app was in the background, where iOS may end the search without a word
    func resumeDiscovery()
    {
        link?.resumeDiscovery()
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
        let browser = NWBrowser(for: .bonjourWithTXTRecord(type: ShootTransfer.service, domain: "local."), using: parameters)
        browser.browseResultsChangedHandler = { [weak self, weak browser] results, _ in
            let discovered = Dictionary(results.compactMap(MacAdvertisement.init).map { ($0.name, $0) },
                uniquingKeysWith: { first, _ in first })
            Task { @MainActor in
                guard let self, let browser, self.receiverBrowser === browser else { return }
                let names = Set(discovered.keys)
                let newlyAvailable = names.subtracting(self.receivers)
                self.advertisements = discovered
                if let paired = self.pairedAdvertisement, let replacement = discovered[paired.name], replacement != paired
                {
                    self.clearConnection()
                }
                if let remembered = self.rememberedMac, self.currentPairing?.id == remembered.id,
                    let renamed = discovered.values.first(where: { $0.pairingID == remembered.id }), renamed != self.pairedAdvertisement
                {
                    self.clearConnection()
                }
                self.receivers = names.sorted()
                self.reconnectMac()
                if self.pairing == nil, let name = newlyAvailable.sorted().first, self.part != .following,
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
                    self.advertisements = [:]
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
        if currentPairing?.id == rememberedMac?.id, rememberedMac != nil { forgetMac() }
        clearConnection()
        retryAfter = .now + .seconds(15)
    }

    private func clearConnection()
    {
        currentPairing = nil
        pairedAdvertisement = nil
        pairing?.cancel()
        pairing = nil
        pairedMac = nil
        pairedCode = nil
    }

    func pair(_ receiver: String, code: String, automatic: Bool = false)
    {
        guard let target = advertisements[receiver], !transferring, part != .following else { return }
        clearConnection()
        pairingIssue = nil
        pairing = Task { [weak self] in
            do
            {
                let uploadCode: String
                let credential: MacPairing?
                if let id = target.pairingID, let instance = target.instance
                {
                    let pairing = MacPairing(id: id, code: code)
                    uploadCode = try await pairing.reconnect(instance: instance)
                    credential = pairing
                }
                else
                {
                    let endpoint = NWEndpoint.service(name: receiver, type: ShootTransfer.service, domain: "local.", interface: nil)
                    try await ShootTransfer.pair(to: endpoint, code: code)
                    uploadCode = code
                    credential = nil
                }
                guard !Task.isCancelled, let self else { return }
                if self.advertisements[receiver] == target, self.part != .following
                {
                    self.pairedAdvertisement = target
                    self.currentPairing = credential
                    self.pairedCode = uploadCode
                    self.pairedMac = receiver
                }
            }
            catch
            {
                guard !Task.isCancelled else { return }
                self?.retryAfter = .now + .seconds(30)
                if automatic
                {
                    self?.pairingIssue = "Couldn’t reconnect. Check Receive Shoot or forget this Mac and pair again."
                    self?.pairing = nil
                    return
                }
                self?.pairingIssue = "Couldn’t pair. Check the Mac and its current code."
                if self?.showsCameraRoll == false { self?.tell("Pairing failed. Check the Mac’s code.") }
            }
            self?.pairing = nil
        }
    }

    func sendShoot()
    {
        guard let receiver = pairedMac, let code = pairedCode, seesPairedMac else { return }
        guard part == .leading, let shoot = activeShoot, canChangeSession, !followersSaving else { return }
        let command = ShootCommand.send(shoot: shoot, receiver: receiver, code: code, sessionName: session?.name, streaming: pairedAdvertisement?.streaming)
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
        if case .clearVerified(let phone, let offer) = command
        {
            guard phone == id.uuidString, !checkingFiles, cleanupOffer == offer,
                let group = sessionGroups.first(where: { $0.id == offer.shoot }) else { return }
            Task { await deleteVerifiedTakes(group, requestedByLead: offer) }
            return
        }
        guard case .send(let shoot, let receiver, let code, let sessionName, let streaming) = command else { cancelTransfer(); return }
        if part == .following
        {
            Logger(subsystem: "graphics.fabric.gossamer", category: "ingest")
                .info("[ingest] Follower received request. Session matches \(shoot == self.activeShoot), allowed \(self.allowsTransfer), busy \(self.isBusy), recordings \(self.recordingCount)")
        }
        guard let current = history?.active, shoot == current.id, !sending, !checkingFiles else { return }
        guard part == .leading || allowsTransfer else { updateTransfer("Permission needed in Session"); return }
        guard !isBusy, !isMakingSplat else { updateTransfer("Busy. Try again later."); return }
        upload(current, receiver: receiver, code: code, sessionName: sessionName, streaming: streaming == true)
    }

    func sendLocal(_ shoot: UUID)
    {
        guard part != .following, canChangeSession, !isMakingSplat, seesPairedMac, let receiver = pairedMac,
            let code = pairedCode, let saved = history?.sessions.first(where: { $0.id == shoot }) else { return }
        upload(saved, receiver: receiver, code: code, sessionName: saved.name, streaming: pairedAdvertisement?.streaming == true)
    }

    private func upload(_ saved: SavedSession, receiver: String, code: String, sessionName: String?, streaming: Bool)
    {
        let shoot = saved.id
        let movies = saved.movies(in: Self.folder)
        guard !movies.isEmpty else { updateTransfer("No recordings in this session"); return }
        let token = UUID()
        request = token
        renewCleanupAuthorization()
        cleanupResult = nil
        sending = true
        updateTransfer("Sending to \(receiver)…")
        transfer = Task { [weak self, id, name] in
            let result: String
            do
            {
                let receipts = try await ShootTransfer.sendVerified(
                    movies, shoot: shoot, phone: id, name: name, sessionName: sessionName,
                    to: .service(name: receiver, type: ShootTransfer.service, domain: "local.", interface: nil), code: code, streaming: streaming
                ) { [weak self] message in
                    Task { @MainActor in
                        if let self, self.request == token { self.updateTransfer(message) }
                    }
                }
                guard let self, self.request == token else { return }
                try self.history?.update(shoot) { $0.verified(receipts) }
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
    var canRecord: Bool { canAim && !transferring && !checkingFiles && !followersCleaning }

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
    var invitation: NetworkRigLink.Leader?
    {
        guard canChangeSession, part != .leading, phones.isEmpty,
            !leaders.contains(where: { $0.id == joined?.id && $0.session.id == joined?.session.id && $0.publicKey == joined?.publicKey })
        else
        {
            return nil
        }
        return leaders.first { !declined.contains($0.session.id) && !trusts($0) }
    }

    func trusts(_ leader: NetworkRigLink.Leader) -> Bool
    {
        trustedLeads.contains { $0.matches(leader) }
    }

    func trustJoinedLead()
    {
        guard let joined, phones.contains(where: { $0.id == joined.id }) else { return }
        remember(TrustedLead(joined))
    }

    private func remember(_ trust: TrustedLead)
    {
        trustedLeads = [trust] + trustedLeads.filter { $0.id != trust.id }
    }

    func setTransferPermission(_ allowed: Bool, for lead: TrustedLead)
    {
        guard let index = trustedLeads.firstIndex(where: { $0.id == lead.id }) else { return }
        trustedLeads[index].allowsTransfer = allowed
        if let joined, trustedLeads[index].matches(joined)
        {
            if !allowed && sending { cancelTransfer() }
            allowsTransfer = allowed
        }
    }

    func setCleanupPermission(_ allowed: Bool, for lead: TrustedLead)
    {
        guard let index = trustedLeads.firstIndex(where: { $0.id == lead.id }) else { return }
        trustedLeads[index].allowsCleanup = allowed
        if let joined, trustedLeads[index].matches(joined) { allowsCleanup = allowed }
    }

    func forgetLead(_ lead: TrustedLead)
    {
        if let joined, lead.matches(joined) { allowsCleanup = false }
        if lead.allowsTransfer { setTransferPermission(false, for: lead) }
        trustedLeads.removeAll { $0.id == lead.id }
    }

    private func autoJoin()
    {
        guard activity == .ready, !showsCameraRoll, !isMakingSplat, !transferring, !isAwaitingFocus,
            part != .leading, phones.isEmpty else { return }
        if let match = JoinChoice.automatic(nearby: leaders, trusted: trustedLeads, skipped: declined, following: joined)
        {
            join(match.leader, choice: match.choice)
        }
    }

    /// What the next take of the session is called
    var nextTake: Take.Label? { part == .leading ? history?.active?.nextTake : nil }

    /// Invites the phones nearby to record along with this one.
    func lead(_ name: String)
    {
        startSession(name, id: UUID())
    }

    func resume(_ saved: SavedSession)
    {
        guard resumable.contains(where: { $0.id == saved.id }) else { return }
        startSession(saved.name, id: saved.id)
    }

    private func startSession(_ name: String, id shoot: UUID)
    {
        guard canChangeSession, part != .following, history != nil else { return }
        do
        {
            if let saved = try DeviceCredential.leadIdentity.read()
            {
                leadIdentity = try Curve25519.KeyAgreement.PrivateKey(rawRepresentation: saved)
            }
            else
            {
                let identity = Curve25519.KeyAgreement.PrivateKey()
                try DeviceCredential.leadIdentity.save(identity.rawRepresentation)
                leadIdentity = identity
            }
            guard let leadIdentity else { return }
            let sessionName = NetworkRigLink.Session(name: name, id: shoot.uuidString).name
            try history?.open(SavedSession(id: shoot, name: sessionName, settings: settings, leadID: id.uuidString,
                leadKey: leadIdentity.publicKey.rawRepresentation))
        }
        catch { problem = error.localizedDescription; return }
        resetTransfer()
        SessionName.remember(name)
        part = .leading
        joined = nil
        session = history?.active?.session
        let restored = history?.active?.settings ?? settings
        let changed = restored != settings
        settings = restored
        connect()
        if changed { Task { await startCameras() } }
    }

    func renameSession(_ name: String)
    {
        guard let old = session, old.name != name else
        {
            return
        }
        SessionName.remember(name)
        let new = NetworkRigLink.Session(name: name, id: old.id)
        session = new
        updateSession { $0.name = new.name }
        link?.rename(new)
    }

    func join(_ leader: NetworkRigLink.Leader, choice: JoinChoice)
    {
        guard canChangeSession, part != .leading, history != nil, leaders.contains(leader),
            let shoot = UUID(uuidString: leader.session.id) else { return }
        do
        {
            try history?.open(SavedSession(id: shoot, name: leader.session.name, settings: settings,
                leadID: leader.id, leadKey: leader.publicKey))
        }
        catch
        {
            decline(leader)
            problem = "Couldn’t reopen this session. Check the lead’s identity and local storage."
            return
        }
        resetTransfer()
        declined.remove(leader.session.id)
        pendingTrust = choice.trust(for: leader)
        forgetAim()
        part = .following
        joined = leader
        session = nil
        connect()
        allowsTransfer = choice.allowTransfer
        allowsCleanup = choice.allowCleanup
    }

    func decline(_ leader: NetworkRigLink.Leader)
    {
        declined.insert(leader.session.id)
    }

    func leaveSession()
    {
        guard !isBusy, !checkingFiles, part != .leading || canChangeSession else { return }
        resetTransfer()
        history?.close()
        leadIdentity = nil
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
        let link = NetworkRigLink(role: part == .leading ? .main : .follower, name: name, phone: id, session: session, identity: leadIdentity)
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

    private func found(_ leaders: [NetworkRigLink.Leader])
    {
        self.leaders = leaders
        if let joined, let renamed = leaders.first(where: {
            $0.id == joined.id && $0.session.id == joined.session.id && $0.publicKey == joined.publicKey
        })
        {
            if renamed.session.name != joined.session.name { updateSession { $0.name = renamed.session.name } }
            self.joined = renamed
        }
        autoJoin()
    }

    private func makeRig(_ link: any RigLink) -> Rig
    {
        let rig = Rig(role: part == .following ? .follower : .main, link: link, status: status)
        rig.shootCommand = { [weak self, weak rig] command in
            Task { @MainActor in
                if let self, let rig, self.rig === rig, self.part == .following { self.handle(command) }
            }
        }
        rig.takeChanged = { [weak self, weak rig, camera, recorder] take in
            guard let take else
            {
                recorder.stop()
                return
            }
            let turns = camera.quarterTurns // Waits for the cameras' setup, so not in the main thread
            Task { @MainActor in
                if let self, let rig, self.rig === rig { self.follow(take, turns) }
            }
        }
        rig.settingsChanged = { [weak self, weak rig] new in
            Task { @MainActor in
                if let self, let rig, self.rig === rig { await self.use(new) }
            }
        }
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
        let connectionChanged = phones.isEmpty != state.phones.isEmpty
        if connectionChanged { renewCleanupAuthorization() }
        phones = state.phones.map { ($0.key, $0.value) }.sorted { $0.id < $1.id }
        clockError = state.clockError
        hasTake = state.hasTake
        if connectionChanged, part == .following, allowsCleanup { tellStatus() }
        if let pendingTrust, let joined, pendingTrust.matches(joined), state.phones[joined.id] != nil
        {
            remember(pendingTrust)
            self.pendingTrust = nil
        }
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
        if part == .leading { updateSession { $0.settings = new } }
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
        status.cleanupOffer = checkingFiles ? nil : cleanupOffer
        status.isCleaning = checkingFiles
        status.cleanupResult = cleanupResult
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
        autoJoin()
        reconnectMac()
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
        let phone = TakeRecorder.Phone(
            id: id, name: name, model: Self.model, isMain: part != .following, sharesName: phones.contains { $0.status.name == name })
        recorder.follow(take, cameras, phone, quarterTurns: turns, to: Self.folder) { rig.shared(at: $0) }
    }

    private func heard(_ event: TakeRecorder.Event)
    {
        switch event
        {
        case .armed:
            cleanupResult = nil
            renewCleanupAuthorization()
            activity = .armed
            currentTake = followed
            if let followed, part == .leading { updateSession { $0.heard(followed.number) } }
            live.forgetWay()
        case .recording: activity = .recording(since: Date())
        case .saved(let url, let dropped):
            if let lastTake, let currentTake, let recordingShoot, recordingShoot == activeShoot
            {
                updateSession { try $0.saved(take: lastTake, number: currentTake.number, url: url) }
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

    func deleteVerifiedTakes(_ group: SessionGroup, requestedByLead offer: CleanupOffer? = nil) async
    {
        guard canChangeSession, group.verified, !isMakingSplat else { return }
        if let offer, offer != cleanupOffer || offer.shoot != group.id { return }
        storageIssue = nil
        checkingFiles = true
        cleanupResult = nil
        tellStatus()
        defer {
            renewCleanupAuthorization()
            checkingFiles = false
            refresh()
            tellStatus()
        }
        let folder = Self.folder, session = group.session, selection = group.recordings
        do
        {
            let urls = try await Task.detached(priority: .utility) {
                try session.checkedFiles(selection, in: folder)
            }.value
            if let offer, offer != cleanupOffer
            {
                cleanupResult = "Cleanup stopped"
                return
            }
            guard !isBusy, !transferring, !isMakingSplat, opened == nil,
                sessionGroups.first(where: { $0.id == group.id })?.recordings == selection,
                urls == group.files.map(\.url) else { throw CocoaError(.fileReadUnknown) }
            for url in urls { try FileManager.default.removeItem(at: url) }
            try history?.finishCleanup(of: group.id)
            if offer != nil
            {
                cleanupResult = "Cleared \(urls.count) verified takes"
                tell("Lead cleared \(urls.count) verified takes.")
            }
        }
        catch
        {
            if offer != nil { cleanupResult = "Cleanup incomplete. Check this phone." }
            storageIssue = "Couldn’t finish cleanup. Check the remaining takes and send them again if needed."
        }
    }

    func delete(_ take: Saved)
    {
        guard !checkingFiles, !sending else { return }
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
