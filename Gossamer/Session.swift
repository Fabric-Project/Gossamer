import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

/// One splat from photos to export: what the window shows.
@MainActor @Observable final class Session
{
    private(set) var phase = Phase.choosing
    private(set) var photos: [PhotoInfo] = []
    private(set) var unreadable: [String] = []
    private(set) var isReading = false
    /// Share of the movies looked through so far.
    private(set) var readProgress = 0.0
    var size = TrainingSize.balanced
    /// How long to train. The number of photos then tells how many steps that is.
    var stepsPerPhoto = TrainingOptions.usualStepsPerPhoto
    /// What was dropped but not confirmed yet. Covers everything else while it is there.
    private(set) var draft: ImportDraft?
    /// What `photos` and `movies` came from, and how
    private(set) var imported: ImportDraft?
    var matches = MatchCount.fast
    /// How often photos that could not be tied to the rest are placed again.
    var retries = 1
    /// The highest degree of spherical harmonics.
    var degree = 3
    /// See `TrainingOptions.density`.
    var density = 0.5
    /// See `SplatSettings.holdsOut`.
    var holdsOut = false
    /// The preset that all settings are those of, or nil if none.
    var preset: Preset?
    {
        get { Preset.allCases.first { $0.values == (size, matches, retries, stepsPerPhoto) } }
        set
        {
            if let newValue
            {
                (size, matches, retries, stepsPerPhoto) = newValue.values
            }
        }
    }
    /// Movies of the same moment, for a splat that moves. Then `photos` has one frame of each.
    private(set) var movies: MovieSet?
    {
        didSet
        {
            movieFrames =
                movies.map { set in
                    // Nudging keeps the movies, and only moves some.
                    let known = set.movies == oldValue?.movies ? movieFrames : []
                    return set.movies.indices.map { i in
                        guard known.indices.contains(i) else
                        {
                            return MovieFrames(set.movies[i], start: set.starts[i], length: set.lengths[i])
                        }
                        known[i].move(to: set.starts[i])
                        return known[i]
                    }
                } ?? []
        }
    }
    /// Small pictures of each movie
    private(set) var movieFrames: [MovieFrames] = []
    /// The part of the movies to use, in seconds since the last of them starts.
    var clipStart = 0.0
    {
        didSet
        {
            if clipStart != oldValue
            {
                showStills()
            }
        }
    }
    var clipLength = 2.0
    /// Whether there is a moving splat to play, and whether it plays.
    private(set) var hasClip = false
    var isPlaying = true { didSet { viewport.play(isPlaying) } }
    /// The same as `stepsPerPhoto` for the frames of a moving splat
    var stepsPerFrame = MovieSettings.usualStepsPerFrame
    private(set) var progress: SplatEngine.Progress?
    private(set) var splatCount = 0
    /// Known once the photos are placed.
    private(set) var found: Reconstruction?
    /// One per photo.
    private(set) var statuses: [PhotoStatus] = []
    /// True once the 3D view has cameras to show.
    private(set) var hasCameras = false
    /// Whether the phone recorded where it was, which is shown until there is something better
    private(set) var hasRecorded = false
    var isRecorded: Bool { if case .choosing = phase { hasRecorded } else { false } }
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
    @ObservationIgnored private var stills: Task<Void, Never>?
    @ObservationIgnored private var recording: Task<Void, Never>?
    /// When the splat was started.
    private(set) var began = Date()

    var isWorking: Bool { if case .working = phase { true } else { false } }
    var isFinished: Bool { if case .finished = phase { true } else { false } }
    var wouldLoseWork: Bool { isWorking || isFinished && !isSaved }

    /// What to call the pictures: "photos", or "frames" if all come from movies.
    func count(_ n: Int) -> String
    {
        let noun = movies != nil ? "movie" : !photos.isEmpty && photos.allSatisfy { $0.time != nil } ? "frame" : "photo"
        return "\(n.formatted()) \(noun)\(n == 1 ? "" : "s")"
    }

    var settings: SplatSettings
    {
        var settings = SplatSettings()
        settings.longestSide = size.longestSide
        settings.matches = matches
        settings.retries = retries
        settings.holdsOut = holdsOut
        settings.training.steps = steps
        settings.training.degree = degree
        settings.training.density = density
        return settings
    }

    var movieSettings: MovieSettings
    {
        var settings = MovieSettings()
        settings.start = clipStart
        settings.length = clipLength
        settings.longestSide = size.longestSide
        settings.training.steps = steps
        settings.training.degree = degree
        settings.training.density = density
        return settings
    }

    /// How many pictures training learns from: the photos, or the frames of all movies in the chosen part.
    var pictureCount: Int
    {
        guard let movies else
        {
            return photos.count
        }
        var part = MovieSettings()
        part.start = clipStart
        part.length = clipLength
        return MovieJob.frameCount(movies: movies, settings: part)
    }

    var steps: Int { TrainingOptions.steps(photos: pictureCount, perPhoto: movies == nil ? stepsPerPhoto : stepsPerFrame) }
    /// The steps per photo that make a difference: fewer or more would hit the limits. Nil if none do.
    var stepsRange: ClosedRange<Double>?
    {
        let n = Double(max(pictureCount, 1))
        let least = max(1000 / n, 1)
        let most = min(10_000 / n, movies == nil ? TrainingOptions.mostStepsPerPhoto : MovieSettings.mostStepsPerFrame)
        return photos.isEmpty || most < 1.05 * least ? nil : least...most
    }

    var estimate: Double
    {
        movies.map { MovieJob.estimate(movies: $0, settings: movieSettings) } ?? SplatJob.estimate(photos: photos, settings: settings)
    }
    /// Seconds that the moving splat lasts. The movies may end before the chosen length.
    var playLength: Double { movies.map { min(clipLength, $0.length - clipStart) } ?? 0 }
    static let clipLengths = 0.5...10.0

    /// Bytes that the frames of a moving splat take, and whether this Mac has room for them.
    var clipMemory: (bytes: Int, fits: Bool)
    {
        guard let movies, let largest = photos.max(by: { $0.width * $0.height < $1.width * $1.height }) else
        {
            return (0, true)
        }
        let bytes = MovieJob.memory(movies: movies, settings: movieSettings, still: largest)
        return (bytes, Double(bytes) < 0.5 * Double(ProcessInfo.processInfo.physicalMemory))
    }

    /// The photo's name. Movies from cameras often have the same one, and then the folder tells which is which.
    func name(of photo: PhotoInfo) -> String
    {
        guard movies != nil else
        {
            return photo.name
        }
        let isUnique = photos.count { $0.url.lastPathComponent == photo.url.lastPathComponent } == 1
        return isUnique
            ? photo.url.lastPathComponent : photo.url.deletingLastPathComponent().lastPathComponent + "/" + photo.url.lastPathComponent
    }

    var problems: [Int] { statuses.indices.filter { statuses[$0].needsAttention } }
    /// The movies that Gossamer Capture made
    var captures: [CaptureFile]
    {
        var seen = Set<URL>()
        return photos.compactMap(\.capture).filter { seen.insert($0.url).inserted }
    }
    var leftOutCount: Int { found?.leftOut.count ?? 0 }
    func status(_ photo: Int) -> PhotoStatus
    {
        statuses.indices.contains(photo) ? statuses[photo] : .waiting
    }

    // MARK: Looking around

    /// Selects a photo, and looks through its camera if it has one.
    func select(_ photo: Int?)
    {
        selection = photo
        viewport.visit(photo)
    }

    /// Goes to the next listed photo, or back.
    func step(_ by: Int)
    {
        let listed = showsProblems ? problems : Array(photos.indices)
        guard !listed.isEmpty else
        {
            return
        }
        guard let selection, let i = listed.firstIndex(of: selection) else
        {
            return select(by > 0 ? listed.first : listed.last)
        }
        select(listed[(i + by + listed.count) % listed.count])
    }

    /// Moves the selection in the list of photos, but not past its ends.
    func move(_ by: Int)
    {
        let listed = showsProblems ? problems : Array(photos.indices)
        guard let selection, let i = listed.firstIndex(of: selection) else
        {
            return select(listed.first)
        }
        if listed.indices.contains(i + by)
        {
            select(listed[i + by])
        }
    }

    private func forgetResult(keepsRecorded: Bool = false)
    {
        recording?.cancel()
        viewport.clear(keepsRecorded: keepsRecorded)
        viewport.showCameras(showsCameras)
        hasRecorded = hasRecorded && keepsRecorded
        losses = []
        finalLoss = nil
        heldMatch = nil
        hasClip = false
        isPlaying = true
        progress = nil
        found = nil
        statuses = []
        hasCameras = hasRecorded
        selection = nil
        showsProblems = false
        splatCount = 0
        photoMatch = nil
    }

    // MARK: Photos

    func choosePhotos()
    {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image, .movie, .folder]
        panel.message = "Choose photos, a folder of photos, or a movie. Or at least 3 movies of the same moment, for a splat that moves."
        if panel.runModal() == .OK
        {
            add(panel.urls)
        }
    }

    /// Adds to the photos chosen so far, or asks what to make of the files.
    func add(_ urls: [URL])
    {
        guard !isWorking, !isReading, !urls.isEmpty else
        {
            return
        }
        if let draft
        {
            draft.stop()
            self.draft = ImportDraft(draft.items + urls, like: draft)
            return
        }
        guard case .choosing = phase, let imported, !photos.isEmpty else
        {
            draft = ImportDraft(urls)
            return
        }
        let all = ImportDraft(imported.items + urls, like: imported)
        // More of the same needs no questions. But movies have to be lined up again, and photos rule out a moving splat.
        if movies != nil
        {
            draft = all
            return
        }
        self.imported = all
        read(urls, adding: photos)
    }

    /// Shows again how the photos or movies are used.
    func changeImport()
    {
        guard case .choosing = phase, !isReading, let imported else
        {
            return
        }
        draft = ImportDraft(imported.items, like: imported)
    }

    /// What was there before stays.
    func cancelImport()
    {
        stopReading()
        draft?.stop()
        draft = nil
    }

    /// Uses the files as the draft says.
    func continueImport()
    {
        guard let draft, draft.canContinue, !isReading else
        {
            return
        }
        if case .choosing = phase
        {
        }
        else
        {
            if wouldLoseWork && !confirmLosingWork(action: "Start Over")
            {
                return
            }
            reset()
            self.draft = draft
        }
        guard draft.kind == .moving, case .done(let set, let stills) = draft.lineUp else
        {
            return read(draft.items, adding: [])
        }
        movies = set
        photos = stills
        unreadable = []
        clipStart = 0
        clipLength = min(2, max(set.length, 0.1))
        accept()
    }

    /// The draft is what is worked with from now on.
    private func accept()
    {
        selection = nil
        imported = draft ?? imported
        draft = nil
    }

    /// Says that a movie started some frames later than thought.
    func nudge(_ movie: Int, by frames: Int)
    {
        guard case .choosing = phase, !isReading, let nudged = movies?.nudging(movie, by: frames) else
        {
            return
        }
        movies = nudged
        clipLength = min(clipLength, nudged.length)
        clipStart = min(clipStart, nudged.length - clipLength)
        showStills()
    }

    /// Shows each movie where the chosen part starts, once nobody has moved that for a moment.
    private func showStills()
    {
        stills?.cancel()
        stills = Task {
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled, let movies, !isWorking else
            {
                return
            }
            photos = movies.stills(at: clipStart, like: photos)
        }
    }

    private func read(_ urls: [URL], adding known: [PhotoInfo])
    {
        isReading = true
        readProgress = 0
        let how = draft ?? imported
        let lens = how?.lens ?? .automatic
        let frames = how?.frames
        reading = Task {
            let work = Task.detached {
                try PhotoInfo.collect(urls, adding: known, lens: lens, frames: frames) { share in
                    try Task.checkCancellation()
                    Task { @MainActor in if self.isReading { self.readProgress = share } }
                }
            }
            let found = await withTaskCancellationHandler {
                try? await work.value
            } onCancel: {
                work.cancel()
            }
            isReading = false
            guard let found, !Task.isCancelled else
            {
                return
            }
            movies = nil
            photos = found.photos
            unreadable = Array(Set((known.isEmpty ? [] : unreadable) + found.unreadable)).sorted()
            accept()
            showRecorded()
        }
    }

    /// Shows where Gossamer Capture says the frames were taken, and what LiDAR saw, until the splat's own cameras are known.
    private func showRecorded()
    {
        recording?.cancel()
        viewport.clear()
        viewport.showCameras(showsCameras)
        hasCameras = false
        hasRecorded = false
        let photos = photos
        guard photos.contains(where: { $0.capture != nil }) else
        {
            return
        }
        recording = Task {
            let scene = await Task.detached { PreviewScene(recorded: photos) }.value
            guard !Task.isCancelled, case .choosing = phase, let scene else
            {
                return
            }
            viewport.showRecorded(scene)
            hasCameras = true
            hasRecorded = true
        }
    }

    func stopReading()
    {
        reading?.cancel()
    }

    func startOver()
    {
        if wouldLoseWork && !confirmLosingWork(action: "Start Over")
        {
            return
        }
        reset()
    }

    private func reset()
    {
        engine?.stop()
        engine = nil
        forgetResult()
        stopReading()
        stills?.cancel()
        phase = .choosing
        photos = []
        unreadable = []
        isSaved = false
        movies = nil
        draft?.stop()
        draft = nil
        imported = nil
    }

    // MARK: Making the splat

    func start()
    {
        guard photos.count >= 3, !isWorking else
        {
            return
        }
        engine?.stop()
        forgetResult(keepsRecorded: true)
        phase = .working
        isSaved = false
        began = Date()
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.start(movies.map { .movies($0, movieSettings) } ?? .photos(photos, settings)) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else
                {
                    return
                }
                switch event
                {
                case .progress(let progress): self.progress = progress
                case .locating(let known):
                    self.statuses = self.photos.indices.map { known.contains($0) ? .used : .waiting }
                    self.hasCameras = true
                case .placed(let found, let held):
                    self.placed(found, held)
                    self.hasCameras = true
                case .playing: self.hasClip = true
                case .training(let count, let loss, let share):
                    self.splatCount = count
                    self.losses.append((share, loss))
                case .finished(let count, let match, let heldMatch, let loss):
                    self.splatCount = count
                    self.photoMatch = match
                    self.heldMatch = heldMatch
                    self.finalLoss = loss
                    self.phase = .finished
                    self.duration = Date().timeIntervalSince(self.began)
                case .failed(let message): self.phase = .failed(message)
                case .stopped: break
                }
            }
        }
    }

    private func placed(_ found: Reconstruction, _ held: Set<Int>)
    {
        self.found = found
        statuses = found.statuses(of: photos.count, held: held)
        viewport.mark(Set(found.shots.filter { found.doubt($0) != nil }.map(\.photo)))
    }

    /// Keeps the photos, so that other settings can be tried.
    func cancel()
    {
        engine?.stop()
        engine = nil
        forgetResult(keepsRecorded: true)
        phase = .choosing
        if !hasRecorded
        {
            showRecorded()
        }
    }

    /// Back to the photos and settings.
    func changeSettings()
    {
        if isFinished && !isSaved && !confirmLosingWork(action: "Go Back")
        {
            return
        }
        cancel()
    }

    func export()
    {
        guard isFinished, !isExporting, let engine else
        {
            return
        }
        let panel = NSSavePanel()
        let type = movies == nil ? "ply" : "trigsbin"
        let first = photos.first
        panel.allowedContentTypes = [UTType(filenameExtension: type) ?? .data]
        var name = first?.time != nil && movies == nil ? first?.url.deletingPathExtension() : first?.url.deletingLastPathComponent()
        // Each camera's movies may have a folder of their own.
        if movies != nil, Set(photos.map { $0.url.deletingLastPathComponent() }).count > 1
        {
            name?.deleteLastPathComponent()
        }
        panel.nameFieldStringValue = "\(name?.lastPathComponent ?? "Splat").\(type)"
        guard panel.runModal() == .OK, let url = panel.url else
        {
            return
        }
        isExporting = true
        engine.export(to: url) { [weak self] error in
            Task { @MainActor in
                guard let self else
                {
                    return
                }
                self.isExporting = false
                if let error
                {
                    self.exportError = error
                }
                else if self.engine === engine
                {
                    self.isSaved = true
                }
            }
        }
    }

    func confirmLosingWork(action: String) -> Bool
    {
        let alert = NSAlert()
        alert.messageText = isWorking ? "Stop making this splat?" : "Discard this splat?"
        alert.informativeText = isWorking ? "What is done so far will be lost." : "It has not been exported yet."
        alert.addButton(withTitle: action)
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }
}
