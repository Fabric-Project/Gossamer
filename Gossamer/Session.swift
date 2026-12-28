import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

/// Settings that go together. The others depend on the photos, or on what the splat is for.
enum Preset: String, CaseIterable {
    case fast = "Fast", balanced = "Balanced", full = "Full"

    var values: (size: TrainingSize, matches: MatchCount, retries: Int, stepsPerPhoto: Double) {
        switch self {
        case .fast: (.fast, .fast, 0, TrainingOptions.usualStepsPerPhoto)
        case .balanced: (.balanced, .fast, 1, TrainingOptions.usualStepsPerPhoto)
        case .full: (.full, .high, 2, 3 * TrainingOptions.usualStepsPerPhoto)
        }
    }
}

/// How large the photos are that a splat learns from.
enum TrainingSize: String, CaseIterable, Identifiable {
    case fast = "Fast", balanced = "Balanced", full = "Full"

    var id: Self { self }
    var longestSide: Int? { switch self { case .fast: 1000; case .balanced: 1600; case .full: nil } }
    var note: String {
        switch self {
        case .fast: "Up to 1000 pixels. Quickest."
        case .balanced: "Up to 1600 pixels. Sharper."
        case .full: "Original size. Slowest, needs the most memory."
        }
    }
}

extension LensKind {
    var title: String { self == .panorama ? "360°" : rawValue.capitalized }
    var note: String {
        switch self {
        case .automatic: "Gossamer finds out from the file and the picture."
        case .normal: "Straight lines look straight, or nearly."
        case .fisheye: "Action cameras, and lenses that see 120° or more."
        case .panorama: "Stitched pictures of all directions, twice as wide as high."
        }
    }
}

extension MatchCount {
    var title: String { rawValue.capitalized }
    var note: String {
        switch self {
        case .fast: "8,192 details per photo. Enough for most."
        case .balanced: "12,288 details per photo. A little slower."
        case .high: "16,384 details per photo. Slowest."
        }
    }
}

/// What became of a photo.
enum PhotoStatus: Equatable {
    /// Not known yet.
    case waiting
    case used
    /// Has a camera, but was kept out of training, to compare the splat with it.
    case heldOut
    /// Used, but it may harm the splat.
    case doubtful(Reconstruction.Doubt)
    case leftOut(LeftOut.Reason)

    var needsAttention: Bool { switch self { case .waiting, .used, .heldOut: false; case .doubtful, .leftOut: true } }
}

/// One splat from photos to export: what the window shows.
@MainActor @Observable final class Session {
    enum Phase { case choosing, working, finished, failed(String) }

    private(set) var phase = Phase.choosing
    private(set) var photos: [PhotoInfo] = []
    private(set) var unreadable: [String] = []
    private(set) var isReading = false
    /// Share of the movies looked through so far.
    private(set) var readProgress = 0.0
    var size = TrainingSize.balanced
    /// How long to train. The number of photos then tells how many steps that is.
    var stepsPerPhoto = TrainingOptions.usualStepsPerPhoto
    var lens = LensKind.automatic { didSet { if lens != oldValue { arrange() } } }
    /// The lens that `photos` are cut for. Differs from `lens` until they are cut again.
    private var arrangedLens = LensKind.automatic
    var matches = MatchCount.fast
    /// How often photos that could not be tied to the rest are placed again.
    var retries = 1
    /// How many frames to take of a movie, or nil to go by how far the camera moves.
    var frames: Int? { didSet { if frames != oldValue { pickFrames() } } }
    /// The highest degree of spherical harmonics.
    var degree = 3
    /// See `TrainingOptions.density`.
    var density = 0.5
    /// See `SplatSettings.holdsOut`.
    var holdsOut = false
    /// The preset that all settings are those of, or nil if none.
    var preset: Preset? {
        get { Preset.allCases.first { $0.values == (size, matches, retries, stepsPerPhoto) } }
        set { if let newValue { (size, matches, retries, stepsPerPhoto) = newValue.values } }
    }
    private(set) var progress: SplatProgress?
    private(set) var splatCount = 0
    /// Known once the photos are placed.
    private(set) var found: Reconstruction?
    /// One per photo.
    private(set) var statuses: [PhotoStatus] = []
    /// True once the 3D view has cameras to show.
    private(set) var hasCameras = false
    /// Index of the photo that is looked at.
    private(set) var selection: Int?
    /// Lists only the photos that need attention.
    var showsProblems = false
    var showsCameras = true { didSet { viewport.showCameras(showsCameras) } }
    /// Seconds the finished splat took.
    private(set) var duration = 0.0
    /// How far the splat was from its photos while it learned, by share of the training done.
    private(set) var losses: [(share: Double, loss: Double)] = []
    private(set) var finalLoss: Double?
    /// How close the finished splat comes to its photos, in dB.
    private(set) var photoMatch: Double?
    /// The same for photos that were kept out of training.
    private(set) var heldMatch: Double?
    var heldCount: Int { statuses.count { $0 == .heldOut } }
    private(set) var isSaved = false
    private(set) var isExporting = false
    var exportError: String?

    let viewport = Viewport()
    @ObservationIgnored private var engine: SplatEngine?
    @ObservationIgnored private var reading: Task<Void, Never>?
    /// When the splat was started.
    private(set) var began = Date()

    var isWorking: Bool { if case .working = phase { true } else { false } }
    var isFinished: Bool { if case .finished = phase { true } else { false } }
    var wouldLoseWork: Bool { isWorking || isFinished && !isSaved }

    /// What to call the pictures: "photos", or "frames" if all come from movies.
    func count(_ n: Int) -> String {
        let noun = !photos.isEmpty && photos.allSatisfy { $0.time != nil } ? "frame" : "photo"
        return "\(n.formatted()) \(noun)\(n == 1 ? "" : "s")"
    }

    var settings: SplatSettings {
        var settings = SplatSettings()
        (settings.longestSide, settings.matches, settings.retries, settings.holdsOut) = (size.longestSide, matches, retries, holdsOut)
        (settings.training.steps, settings.training.degree, settings.training.density) = (steps, degree, density)
        return settings
    }

    var steps: Int { TrainingOptions.steps(photos: photos.count, perPhoto: stepsPerPhoto) }
    /// The steps per photo that make a difference: fewer or more would hit the limits. Nil if none do.
    var stepsRange: ClosedRange<Double>? {
        let n = Double(max(photos.count, 1)), least = max(1000 / n, 1), most = min(10_000 / n, TrainingOptions.mostStepsPerPhoto)
        return photos.isEmpty || most < 1.05 * least ? nil : least...most
    }

    var estimate: Double { SplatJob.estimate(photos: photos, settings: settings) }

    var problems: [Int] { statuses.indices.filter { statuses[$0].needsAttention } }
    var leftOutCount: Int { found?.leftOut.count ?? 0 }
    func status(_ photo: Int) -> PhotoStatus { statuses.indices.contains(photo) ? statuses[photo] : .waiting }

    // MARK: Looking around

    /// Selects a photo, and looks through its camera if it has one.
    func select(_ photo: Int?) {
        selection = photo
        viewport.visit(photo)
    }

    /// Goes to the next listed photo, or back.
    func step(_ by: Int) {
        let listed = showsProblems ? problems : Array(photos.indices)
        guard !listed.isEmpty else { return }
        guard let selection, let i = listed.firstIndex(of: selection) else { return select(by > 0 ? listed.first : listed.last) }
        select(listed[(i + by + listed.count) % listed.count])
    }

    /// Moves the selection in the list of photos, but not past its ends.
    func move(_ by: Int) {
        let listed = showsProblems ? problems : Array(photos.indices)
        guard let selection, let i = listed.firstIndex(of: selection) else { return select(listed.first) }
        if listed.indices.contains(i + by) { select(listed[i + by]) }
    }

    private func forgetResult() {
        viewport.clear()
        viewport.showCameras(showsCameras)
        (losses, finalLoss, heldMatch) = ([], nil, nil)
        (progress, found, statuses, hasCameras, selection, showsProblems, splatCount, photoMatch) = (nil, nil, [], false, nil, false, 0, nil)
    }

    // MARK: Photos

    func choosePhotos() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image, .movie, .folder]
        panel.message = "Choose photos, a folder of photos, or a movie."
        if panel.runModal() == .OK { add(panel.urls) }
    }

    /// Adds to the photos chosen so far, or starts over if a splat was already made.
    func add(_ urls: [URL]) {
        guard !isWorking, !isReading, !urls.isEmpty else { return }
        if case .choosing = phase {} else {
            if wouldLoseWork && !confirmLosingWork(action: "Start Over") { return }
            reset()
        }
        read(urls, adding: photos)
    }

    var hasMovies: Bool { photos.contains { $0.time != nil } }

    /// Picks the frames of all movies again.
    private func pickFrames() {
        guard case .choosing = phase, !isReading, hasMovies else { return }
        read(Array(Set(photos.filter { $0.time != nil }.map(\.url))), adding: photos.filter { $0.time == nil })
    }

    private func read(_ urls: [URL], adding known: [PhotoInfo]) {
        (isReading, readProgress) = (true, 0)
        let lens = lens, frames = frames
        reading = Task {
            let work = Task.detached {
                try PhotoInfo.collect(urls, adding: known, lens: lens, frames: frames) { share in
                    try Task.checkCancellation()
                    Task { @MainActor in if self.isReading { self.readProgress = share } }
                }
            }
            let found = await withTaskCancellationHandler { try? await work.value } onCancel: { work.cancel() }
            isReading = false
            guard let found, !Task.isCancelled else { return }
            (photos, arrangedLens) = (found.photos, lens)
            selection = nil
            unreadable = Array(Set(unreadable + found.unreadable)).sorted()
        }
    }

    /// Cuts the photos chosen so far as `lens` needs it.
    private func arrange() {
        guard case .choosing = phase, !isReading, !photos.isEmpty, lens != arrangedLens else { return }
        (isReading, readProgress) = (true, 0)
        let known = photos, lens = lens
        reading = Task {
            let changed = await Task.detached { PhotoInfo.changed(known, to: lens) }.value
            isReading = false
            guard !Task.isCancelled else {
                self.lens = arrangedLens
                return
            }
            (photos, arrangedLens) = (changed, lens)
            selection = nil
        }
    }

    func stopReading() { reading?.cancel() }

    func startOver() {
        if wouldLoseWork && !confirmLosingWork(action: "Start Over") { return }
        reset()
    }

    private func reset() {
        engine?.stop()
        engine = nil
        forgetResult()
        stopReading()
        (phase, photos, unreadable, isSaved) = (.choosing, [], [], false)
        (arrangedLens, lens) = (.automatic, .automatic)
    }

    // MARK: Making the splat

    func start() {
        guard photos.count >= 3, !isWorking else { return }
        engine?.stop()
        forgetResult()
        (phase, isSaved, began) = (.working, false, Date())
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.start(photos, settings) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else { return }
                switch event {
                case .progress(let progress): self.progress = progress
                case .locating(let known):
                    self.statuses = self.photos.indices.map { known.contains($0) ? .used : .waiting }
                    self.hasCameras = true
                case .placed(let found, let held): self.placed(found, held)
                case .training(let count, let loss, let share):
                    self.splatCount = count
                    self.losses.append((share, loss))
                case .finished(let count, let match, let heldMatch, let loss): (self.splatCount, self.photoMatch, self.heldMatch, self.finalLoss, self.phase, self.duration) = (count, match, heldMatch, loss, .finished, Date().timeIntervalSince(self.began))
                case .failed(let message): self.phase = .failed(message)
                case .stopped: break
                }
            }
        }
    }

    private func placed(_ found: Reconstruction, _ held: Set<Int>) {
        self.found = found
        var statuses = [PhotoStatus](repeating: .waiting, count: photos.count)
        for shot in found.shots { statuses[shot.photo] = held.contains(shot.photo) ? .heldOut : found.doubt(shot).map { .doubtful($0) } ?? .used }
        for photo in found.leftOut { statuses[photo.photo] = .leftOut(photo.reason) }
        self.statuses = statuses
        viewport.mark(Set(found.shots.filter { found.doubt($0) != nil }.map(\.photo)))
    }

    /// Keeps the photos, so that other settings can be tried.
    func cancel() {
        engine?.stop()
        engine = nil
        forgetResult()
        phase = .choosing
    }

    /// Back to the photos and settings.
    func changeSettings() {
        if isFinished && !isSaved && !confirmLosingWork(action: "Go Back") { return }
        cancel()
    }

    func export() {
        guard isFinished, !isExporting, let engine else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "ply") ?? .data]
        let first = photos.first, name = first?.time != nil ? first?.url.deletingPathExtension() : first?.url.deletingLastPathComponent()
        panel.nameFieldStringValue = "\(name?.lastPathComponent ?? "Splat").ply"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        isExporting = true
        engine.export(to: url) { [weak self] error in
            Task { @MainActor in
                guard let self else { return }
                self.isExporting = false
                if let error { self.exportError = error } else if self.engine === engine { self.isSaved = true }
            }
        }
    }

    func confirmLosingWork(action: String) -> Bool {
        let alert = NSAlert()
        alert.messageText = isWorking ? "Stop making this splat?" : "Discard this splat?"
        alert.informativeText = isWorking ? "What is done so far will be lost." : "It has not been exported yet."
        alert.addButton(withTitle: action)
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }
}
