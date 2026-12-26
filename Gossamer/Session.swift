import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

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
    /// Used, but it may harm the splat.
    case doubtful(Reconstruction.Doubt)
    case leftOut(LeftOut.Reason)

    var needsAttention: Bool { switch self { case .waiting, .used: false; case .doubtful, .leftOut: true } }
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
    var matches = MatchCount.fast
    /// How often photos that could not be tied to the rest are placed again.
    var retries = 1
    var matchesColors = true
    /// Movies of the same moment, for a splat that moves. Then `photos` has one frame of each.
    private(set) var movies: MovieSet? {
        didSet { movieFrames = movies.map { set in set.movies.indices.map { MovieFrames(set.movies[$0], start: set.starts[$0], length: set.lengths[$0]) } } ?? [] }
    }
    /// Small pictures of each movie
    private(set) var movieFrames: [MovieFrames] = []
    /// The part of the movies to use, in seconds since the last of them starts.
    var clipStart = 0.0 { didSet { if clipStart != oldValue { showStills() } } }
    var clipLength = 2.0
    /// Why the movies that were dropped can't make a splat that moves.
    private(set) var movieProblem: String?
    private(set) var problemMovies: [URL] = []
    /// Whether there is a moving splat to play, and whether it plays.
    private(set) var hasClip = false
    var isPlaying = true { didSet { viewport.play(isPlaying) } }
    private(set) var progress: SplatEngine.Progress?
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
    /// How close the finished splat comes to its photos, in dB.
    private(set) var photoMatch: Double?
    private(set) var isSaved = false
    private(set) var isExporting = false
    var exportError: String?

    let viewport = Viewport()
    @ObservationIgnored private var engine: SplatEngine?
    @ObservationIgnored private var reading: Task<Void, Never>?
    @ObservationIgnored private var stills: Task<Void, Never>?
    @ObservationIgnored private var began = Date()

    var isWorking: Bool { if case .working = phase { true } else { false } }
    var isFinished: Bool { if case .finished = phase { true } else { false } }
    var wouldLoseWork: Bool { isWorking || isFinished && !isSaved }

    /// What to call the pictures: "photos", or "frames" if all come from movies.
    func count(_ n: Int) -> String {
        let noun = movies != nil ? "movie" : !photos.isEmpty && photos.allSatisfy { $0.time != nil } ? "frame" : "photo"
        return "\(n.formatted()) \(noun)\(n == 1 ? "" : "s")"
    }

    var settings: SplatSettings {
        var settings = SplatSettings()
        (settings.longestSide, settings.matches, settings.retries, settings.matchesColors) = (size.longestSide, matches, retries, matchesColors)
        return settings
    }

    var movieSettings: MovieSettings {
        var settings = MovieSettings()
        (settings.start, settings.length, settings.longestSide, settings.matchesColors) = (clipStart, clipLength, size.longestSide, matchesColors)
        return settings
    }

    var estimate: Double { movies.map { MovieJob.estimate(movies: $0, settings: movieSettings) } ?? SplatJob.estimate(photos: photos, settings: settings) }
    /// Seconds that the moving splat lasts. The movies may end before the chosen length.
    var playLength: Double { movies.map { min(clipLength, $0.length - clipStart) } ?? 0 }
    static let clipLengths = 0.5...10.0

    /// Bytes that the frames of a moving splat take, and whether this Mac has room for them.
    var clipMemory: (bytes: Int, fits: Bool) {
        guard let movies, let largest = photos.max(by: { $0.width * $0.height < $1.width * $1.height }) else { return (0, true) }
        let bytes = MovieJob.memory(movies: movies, settings: movieSettings, still: largest)
        return (bytes, Double(bytes) < 0.5 * Double(ProcessInfo.processInfo.physicalMemory))
    }

    /// The photo's name. Movies from cameras often have the same one, and then the folder tells which is which.
    func name(of photo: PhotoInfo) -> String {
        guard movies != nil else { return photo.name }
        let isUnique = photos.count { $0.url.lastPathComponent == photo.url.lastPathComponent } == 1
        return isUnique ? photo.url.lastPathComponent : photo.url.deletingLastPathComponent().lastPathComponent + "/" + photo.url.lastPathComponent
    }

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

    private func forgetResult() {
        viewport.clear()
        viewport.showCameras(showsCameras)
        (progress, found, statuses, hasCameras, selection, showsProblems, splatCount, photoMatch, hasClip, isPlaying) = (nil, nil, [], false, nil, false, 0, nil, false, true)
    }

    // MARK: Photos

    func choosePhotos() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image, .movie, .folder]
        panel.message = "Choose photos, a folder of photos, or a movie. Or at least 3 movies of the same moment, for a splat that moves."
        if panel.runModal() == .OK { add(panel.urls) }
    }

    /// Adds to the photos chosen so far, or starts over if a splat was already made.
    func add(_ urls: [URL]) {
        guard !isWorking, !isReading, !urls.isEmpty else { return }
        if case .choosing = phase {} else {
            if wouldLoseWork && !confirmLosingWork(action: "Start Over") { return }
            reset()
        }
        (isReading, readProgress, movieProblem, problemMovies) = (true, 0, nil, [])
        // A few movies and nothing else are cameras that filmed the same moment.
        let files = PhotoInfo.files(in: urls), all = (movies?.movies ?? []) + files.movies
        if files.photos.isEmpty, photos.isEmpty || movies != nil, all.count >= 3 { return lineUp(all) }
        if movies != nil { isReading = false; return }
        collect(urls)
    }

    /// Makes a still splat of the movies after all.
    func useAsPhotos() {
        let urls = movies?.movies ?? problemMovies
        guard !isWorking, !isReading, !urls.isEmpty else { return }
        reset()
        (isReading, readProgress) = (true, 0)
        collect(urls)
    }

    private func lineUp(_ urls: [URL]) {
        var seen = Set<String>()
        let urls = urls.filter { seen.insert($0.standardizedFileURL.path).inserted }
        reading = Task {
            let work = Task.detached { () -> (MovieSet, [PhotoInfo]) in
                let set = try MovieSet(urls)
                return (set, try set.stills(at: 0))
            }
            let result = await work.result
            isReading = false
            guard !Task.isCancelled else { return }
            switch result {
            case .success(let (set, stills)):
                (movies, photos, selection) = (set, stills, nil)
                (clipStart, clipLength) = (0, min(2, max(set.length, 0.1)))
            case .failure(let error): (movies, photos, movieProblem, problemMovies) = (nil, [], error.localizedDescription, urls)
            }
        }
    }

    /// Shows each movie where the chosen part starts, once nobody has moved that for a moment.
    private func showStills() {
        stills?.cancel()
        stills = Task {
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled, let movies, !isWorking else { return }
            photos = movies.stills(at: clipStart, like: photos)
        }
    }

    private func collect(_ urls: [URL]) {
        let known = photos
        reading = Task {
            let work = Task.detached {
                try PhotoInfo.collect(urls, adding: known) { share in
                    try Task.checkCancellation()
                    Task { @MainActor in if self.isReading { self.readProgress = share } }
                }
            }
            let found = await withTaskCancellationHandler { try? await work.value } onCancel: { work.cancel() }
            isReading = false
            guard let found, !Task.isCancelled else { return }
            photos = found.photos
            selection = nil
            unreadable = Array(Set(unreadable + found.unreadable)).sorted()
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
        stills?.cancel()
        (phase, photos, unreadable, isSaved, movies, movieProblem, problemMovies) = (.choosing, [], [], false, nil, nil, [])
    }

    // MARK: Making the splat

    func start() {
        guard photos.count >= 3, !isWorking else { return }
        engine?.stop()
        forgetResult()
        (phase, isSaved, began) = (.working, false, Date())
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.start(movies.map { .movies($0, movieSettings) } ?? .photos(photos, settings)) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else { return }
                switch event {
                case .progress(let progress): self.progress = progress
                case .locating(let known):
                    self.statuses = self.photos.indices.map { known.contains($0) ? .used : .waiting }
                    self.hasCameras = true
                case .placed(let found):
                    self.placed(found)
                    self.hasCameras = true
                case .playing: self.hasClip = true
                case .training(let count): self.splatCount = count
                case .finished(let count, let match): (self.splatCount, self.photoMatch, self.phase, self.duration) = (count, match, .finished, Date().timeIntervalSince(self.began))
                case .failed(let message): self.phase = .failed(message)
                case .stopped: break
                }
            }
        }
    }

    private func placed(_ found: Reconstruction) {
        self.found = found
        var statuses = [PhotoStatus](repeating: .waiting, count: photos.count)
        for shot in found.shots { statuses[shot.photo] = found.doubt(shot).map { .doubtful($0) } ?? .used }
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
        let type = movies == nil ? "ply" : "trigsbin", first = photos.first
        panel.allowedContentTypes = [UTType(filenameExtension: type) ?? .data]
        var name = first?.time != nil && movies == nil ? first?.url.deletingPathExtension() : first?.url.deletingLastPathComponent()
        // Each camera's movies may have a folder of their own.
        if movies != nil, Set(photos.map { $0.url.deletingLastPathComponent() }).count > 1 { name?.deleteLastPathComponent() }
        panel.nameFieldStringValue = "\(name?.lastPathComponent ?? "Splat").\(type)"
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
