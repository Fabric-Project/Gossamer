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
    /// Movies of the same moment, for a splat that moves. Then `photos` has one frame of each.
    private(set) var movies: MovieSet?
    {
        didSet
        {
            guard let movies else
            {
                movieFrames = []
                return
            }
            // Nudging keeps the movies, and only moves some.
            guard movies.movies == oldValue?.movies, movies.tracks == oldValue?.tracks else
            {
                movieFrames = MovieFrames.all(of: movies)
                return
            }
            for frames in movieFrames
            {
                frames.move(to: movies.starts[frames.movie])
            }
        }
    }
    /// Small pictures of each movie, followed by those of its LiDAR if it has that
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
    /// Whether the cameras moved while they filmed. Movies of Gossamer Capture tell, others don't.
    var camerasMove = false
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
    private(set) var isExported = false
    /// Cameras that came along with the photos or movies
    private(set) var given: CameraFit?
    /// Why cameras that came along can't be used
    private(set) var givenProblem: String?
    /// The last cameras that Gossamer worked out, and for what
    private(set) var solved: (key: CameraKey, found: Reconstruction)?
    /// Whether the splat that is being made, or was, didn't need its cameras found
    private(set) var usedKnown = false
    /// Whether it goes on with a finished splat
    private(set) var isRefining = false
    /// Where all of this was saved, or opened from, and whether there is a splat in it
    private(set) var project: URL?
    private(set) var projectHasSplat = false
    private(set) var isOpening = false
    /// A splat that moves needs all its frames prepared to go on, which a project doesn't have.
    private(set) var wasOpened = false
    private(set) var isExporting = false
    var exportError: String?

    let viewport = Viewport()
    @ObservationIgnored private var engine: SplatEngine?
    @ObservationIgnored private var reading: Task<Void, Never>?
    @ObservationIgnored private var stills: Task<Void, Never>?
    @ObservationIgnored private var recording: Task<Void, Never>?
    /// When the splat was started, moved on by the length of each pause.
    private(set) var began = Date()
    /// Since when the work is paused
    private(set) var pausedSince: Date?
    var isPaused: Bool { pausedSince != nil }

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
        settings.camerasMove = camerasMove
        settings.matches = matches
        settings.retries = retries
        settings.holdsOut = holdsOut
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

    var steps: Int { TrainingOptions.steps(photos: pictureCount, perPhoto: movies == nil ? stepsPerPhoto : stepsPerFrame, most: mostSteps) }
    private var mostSteps: Int
    {
        movies.map { MovieSettings.mostSteps(at: MovieJob.frameRate(movies: $0, settings: MovieSettings())) } ?? TrainingOptions.mostSteps
    }
    /// The steps per photo that make a difference: fewer or more would hit the limits. Nil if none do.
    var stepsRange: ClosedRange<Double>?
    {
        let n = Double(max(pictureCount, 1))
        let least = max(1000 / n, 1)
        let most = min(Double(mostSteps) / n, movies == nil ? TrainingOptions.mostStepsPerPhoto : MovieSettings.mostStepsPerFrame)
        return photos.isEmpty || most < 1.05 * least ? nil : least...most
    }

    var estimate: Double
    {
        let isPlaced = knownCameras != nil
        return movies.map { MovieJob.estimate(movies: $0, settings: movieSettings, isPlaced: isPlaced) }
            ?? SplatJob.estimate(photos: photos, settings: settings, isPlaced: isPlaced)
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
        // Several lenses of one movie share its name.
        let isUnique = Set(photos.map(\.url).filter { $0.lastPathComponent == photo.url.lastPathComponent }).count == 1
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

    // MARK: Cameras

    /// Cameras that need not be found any more
    var knownCameras: Reconstruction?
    {
        if let given
        {
            return given.reconstruction
        }
        guard let solved, solved.key == CameraKey(self) else
        {
            return nil
        }
        return solved.found
    }

    /// Where they came from
    var cameraSource: (name: String, explanation: String)?
    {
        if let given, let known = imported?.check?.known
        {
            return ("From \(known.tool)", "The cameras of \(given.matched) of \(count(given.total)) are known already.")
        }
        return knownCameras == nil ? nil : ("From Last Time", "Nothing changed that the cameras depend on, so they are used again.")
    }

    func forgetCameras()
    {
        solved = nil
        imported?.usesCameras = false
        fitCameras()
    }

    /// Goes back to the cameras that came along.
    func useCameras()
    {
        imported?.usesCameras = true
        fitCameras()
    }

    private func fitCameras()
    {
        given = nil
        givenProblem = nil
        guard let imported, imported.usesCameras else
        {
            return
        }
        switch imported.fit(photos, isMoving: movies != nil)
        {
        case .unknown: break
        case .fit(let fit): given = fit
        case .failed(let reason): givenProblem = reason
        }
    }

    private var cameras: Reconstruction? { found ?? knownCameras }
    var canSaveCameras: Bool { !isWorking && !isExporting && !isReading && draft == nil && cameras != nil }

    /// Asks for a folder, and saves where the pictures were taken for other tools, and for going on later.
    func saveCameras()
    {
        guard canSaveCameras, let cameras else
        {
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(suggestedName) Cameras"
        panel.message = "Saves a folder that COLMAP can read. Drop it into Gossamer to go on from here."
        panel.prompt = "Save Cameras"
        guard panel.runModal() == .OK, let url = panel.url else
        {
            return
        }
        do
        {
            try save(cameras, to: url)
        }
        catch
        {
            exportError = error.localizedDescription
        }
    }

    func save(_ cameras: Reconstruction, to folder: URL) throws
    {
        try cameras.save(to: folder, photos: photos, isMoving: movies != nil, use: use)
    }

    private var use: SavedCameras.Use
    {
        var use = SavedCameras.Use()
        use.lens = imported?.lens.rawValue
        use.frames = imported?.frames
        use.clock = movies?.clock.rawValue
        use.nudges = movies?.nudges
        use.settings = savedSettings
        return use
    }

    /// Saves a project, with the splat if there is one.
    func save(to url: URL, copiesMedia: Bool)
    {
        guard canSaveCameras, let cameras else
        {
            return
        }
        isExporting = true
        let hasSplat = isFinished
        let done: @Sendable (String?) -> Void = { [weak self] problem in
            Task { @MainActor in self?.saved(url, hasSplat: hasSplat, problem) }
        }
        let (photos, use, isMoving) = (photos, use, movies != nil)
        if hasSplat, let engine
        {
            let results = SavedSplat.Results(match: photoMatch ?? 0, heldMatch: heldMatch, loss: finalLoss ?? 0, seconds: duration)
            engine.save(cameras, to: url, photos: photos, use: use, results: results, copiesMedia: copiesMedia, done: done)
            return
        }
        Task.detached {
            let result = Result { try cameras.save(to: url, photos: photos, isMoving: isMoving, use: use, copiesMedia: copiesMedia) }
            if case .failure(let error) = result { done(error.localizedDescription) } else { done(nil) }
        }
    }

    private func saved(_ url: URL, hasSplat: Bool, _ problem: String?)
    {
        isExporting = false
        exportError = problem
        if problem == nil
        {
            project = url
            projectHasSplat = hasSplat
            isSaved = isSaved || hasSplat
            NSDocumentController.shared.noteNewRecentDocumentURL(url)
        }
    }

    /// Nudges and settings from when the cameras were saved, if they brought the photos or movies along
    private func reopen()
    {
        guard let check = imported?.check, check.isReopened, let use = check.known?.saved?.use else
        {
            return
        }
        for (movie, frames) in (use.nudges ?? []).enumerated() where frames != 0 && movie < movies?.movies.count ?? 0
        {
            // All lenses of a movie are nudged together, and only the first has no track.
            guard movies?.tracks[movie] == nil else
            {
                continue
            }
            movies = movies?.nudging(movie, by: frames) ?? movies
        }
        useSettings(use.settings)
        guard let known = check.known, known.folder.pathExtension == SavedCameras.projectExtension else
        {
            return
        }
        project = known.folder
        projectHasSplat = known.saved?.splat != nil
        if let splat = known.saved?.splat, let given, !given.isGuess
        {
            show(splat, in: known.folder, given.reconstruction)
        }
    }

    /// Goes right to the finished splat of a project.
    private func show(_ splat: SavedSplat, in folder: URL, _ cameras: Reconstruction)
    {
        engine?.stop()
        forgetResult()
        var found = cameras
        found.needsCheck = false // The splat already fits them.
        phase = .working
        isOpening = true
        wasOpened = true
        usedKnown = true
        duration = splat.results.seconds
        began = Date()
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.open(splat, in: folder, photos, found, settings) { [weak self] event in
            Task { @MainActor in
                if let self, self.engine === engine
                {
                    self.handle(event)
                }
            }
        }
    }

    /// Starts anew with other files.
    func begin(_ draft: ImportDraft) -> ImportDraft
    {
        reset()
        self.draft = draft
        return draft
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
        resume()
        recording?.cancel()
        viewport.clear(keepsRecorded: keepsRecorded)
        viewport.showCameras(showsCameras)
        hasRecorded = hasRecorded && keepsRecorded
        losses = []
        isExported = false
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
        panel.allowedContentTypes = [.image, .movie, .folder, .gossamerProject]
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
        if urls.count == 1, urls[0].pathExtension == SavedCameras.projectExtension
        {
            return open(urls[0])
        }
        if let draft
        {
            draft.stop()
            self.draft = Self.adding(urls, to: draft)
            return
        }
        // Cameras alone belong to what is there already.
        if let imported, KnownCameras.arePresent(in: urls), !Self.hasMedia(urls)
        {
            draft = Self.adding(urls, to: imported)
            return
        }
        guard case .choosing = phase, let imported, !photos.isEmpty else
        {
            draft = ImportDraft(urls)
            return
        }
        let all = Self.adding(urls, to: imported)
        // More of the same needs no questions. But movies have to be lined up again, and photos rule out a moving splat.
        if movies != nil
        {
            draft = all
            return
        }
        self.imported = all
        read(urls, adding: photos)
    }

    private static func hasMedia(_ urls: [URL]) -> Bool
    {
        let files = PhotoInfo.files(in: urls)
        return !files.photos.isEmpty || !files.movies.isEmpty
    }

    /// The newest cameras replace those from before.
    private static func adding(_ urls: [URL], to draft: ImportDraft) -> ImportDraft
    {
        guard KnownCameras.arePresent(in: urls) else
        {
            return ImportDraft(draft.items + urls, like: draft)
        }
        return ImportDraft(hasMedia(urls) ? draft.items + urls : draft.items, cameras: urls, like: draft)
    }

    var canAddCameras: Bool { !isWorking && !isReading && !isExporting && (draft ?? imported) != nil }

    /// Asks for a folder with cameras for the photos or movies that are there.
    func chooseCameras()
    {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose a COLMAP folder: the one with cameras and images in it as .bin or .txt, or one around it."
        panel.prompt = "Add Cameras"
        guard panel.runModal() == .OK, let folder = panel.url else
        {
            return
        }
        guard KnownCameras.arePresent(in: [folder]) else
        {
            return sayNoCameras(in: folder)
        }
        addCameras([folder])
    }

    /// Takes only the cameras from there, even if there are photos too.
    func addCameras(_ folders: [URL])
    {
        guard canAddCameras, let current = draft ?? imported else
        {
            return
        }
        draft?.stop()
        draft = ImportDraft(current.items, cameras: folders, like: current)
    }

    private func sayNoCameras(in folder: URL)
    {
        let alert = NSAlert()
        alert.messageText = "There are no COLMAP cameras in “\(folder.lastPathComponent)”"
        alert.informativeText = "The folder, or one inside it, needs cameras and images as .bin or .txt files. COLMAP usually puts them in sparse/0."
        alert.runModal()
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

    /// Reads the same files in another way. What was there before stays if that is stopped.
    func readAgain(lens: LensKind, frames: Int?)
    {
        guard case .choosing = phase, !isReading, movies == nil, let imported else
        {
            return
        }
        let changed = ImportDraft(imported.items, like: imported)
        changed.lens = lens
        changed.frames = frames
        read(changed.items, adding: [], as: changed)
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
            return read(draft.check?.files ?? draft.items, adding: [])
        }
        movies = set
        photos = stills
        unreadable = []
        clipStart = 0
        clipLength = min(2, max(set.length, 0.1))
        camerasMove = draft.check?.turned.isEmpty == false
        accept()
        reopen()
    }

    /// The draft is what is worked with from now on.
    private func accept()
    {
        selection = nil
        imported = draft ?? imported
        draft = nil
        fitCameras()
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

    private func read(_ urls: [URL], adding known: [PhotoInfo], as changed: ImportDraft? = nil)
    {
        isReading = true
        readProgress = 0
        let how = changed ?? draft ?? imported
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
            let isNew = draft != nil
            // Its cameras can only be used once they are read.
            await (changed ?? imported)?.settled()
            imported = changed ?? imported
            accept()
            if isNew
            {
                reopen()
            }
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
        given = nil
        givenProblem = nil
        isRefining = false
        isOpening = false
        project = nil
        projectHasSplat = false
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
        isRefining = false
        wasOpened = false
        duration = 0
        began = Date()
        let known = knownCameras
        usedKnown = known != nil
        let key = CameraKey(self)
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.start(movies.map { .movies($0, movieSettings, known) } ?? .photos(photos, settings, known)) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else
                {
                    return
                }
                if case .placed(let found, _) = event, self.given == nil
                {
                    self.solved = (key, found)
                }
                self.handle(event)
            }
        }
    }

    private func handle(_ event: SplatEngine.Event)
    {
        switch event
        {
        case .progress(let progress): self.progress = progress
        case .locating(let known):
            statuses = photos.indices.map { known.contains($0) ? .used : .waiting }
            hasCameras = true
        case .placed(let found, let held):
            placed(found, held)
            hasCameras = true
        case .playing: hasClip = true
        case .training(let count, let loss, let share):
            splatCount = count
            losses.append((share, loss))
        case .finished(let count, let match, let heldMatch, let loss):
            resume()
            splatCount = count
            photoMatch = match
            self.heldMatch = heldMatch
            finalLoss = loss
            phase = .finished
            isRefining = false
            isOpening = false
            duration += Date().timeIntervalSince(began)
        case .failed(let message):
            resume()
            phase = .failed(message)
            isRefining = false
            isOpening = false
        case .opened(let splat):
            splatCount = splat.count
            photoMatch = splat.results.match
            heldMatch = splat.results.heldMatch
            finalLoss = splat.results.loss
            phase = .finished
            isOpening = false
            isSaved = true
        case .stopped: break
        }
    }

    var canTrainMore: Bool { isFinished && !isExporting && draft == nil && engine != nil && !(wasOpened && movies != nil) }

    /// Goes on with the finished splat for as many steps as it took.
    func trainMore()
    {
        guard canTrainMore, let engine else
        {
            return
        }
        phase = .working
        isRefining = true
        isSaved = false
        isExported = false
        losses = []
        began = Date()
        engine.refine(steps: steps) { [weak self] event in
            Task { @MainActor in
                if let self, self.engine === engine
                {
                    self.handle(event)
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

    /// Opening a project can't be paused.
    func pause()
    {
        guard isWorking, !isOpening, !isPaused else
        {
            return
        }
        pausedSince = Date()
        engine?.pause(true, draws: true)
    }

    func resume()
    {
        guard let pausedSince else
        {
            return
        }
        began += Date().timeIntervalSince(pausedSince)
        self.pausedSince = nil
        engine?.pause(false)
    }

    /// Asks first if something would be lost. A finished splat that was trained more keeps what it learned.
    func askToCancel()
    {
        guard isWorking, isRefining || isOpening || confirmLosingWork(action: "Stop") else
        {
            return
        }
        // It may have finished while the question was there.
        if isWorking
        {
            cancel()
        }
    }

    /// Keeps the photos, so that other settings can be tried.
    func cancel()
    {
        // The finished splat stays, with what it learned since.
        if isRefining, isWorking
        {
            engine?.stop()
            resume()
            return
        }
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

    /// After the movie, or the folder that the photos or movies are in
    var suggestedName: String
    {
        if let project
        {
            return project.deletingPathExtension().lastPathComponent
        }
        let first = photos.first
        var name = first?.time != nil && movies == nil ? first?.url.deletingPathExtension() : first?.url.deletingLastPathComponent()
        // Each camera's movies may have a folder of their own.
        if movies != nil, Set(photos.map { $0.url.deletingLastPathComponent() }).count > 1
        {
            name?.deleteLastPathComponent()
        }
        return name?.lastPathComponent ?? "Splat"
    }

    func export()
    {
        guard isFinished, !isExporting, let engine else
        {
            return
        }
        let panel = NSSavePanel()
        let type = movies == nil ? "ply" : "trigsbin"
        panel.allowedContentTypes = [UTType(filenameExtension: type) ?? .data]
        panel.nameFieldStringValue = "\(suggestedName).\(type)"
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
                    self.isExported = true
                }
            }
        }
    }

    func confirmLosingWork(action: String) -> Bool
    {
        let alert = NSAlert()
        alert.messageText = isWorking ? "Stop making this splat?" : "Discard this splat?"
        alert.informativeText = isWorking ? "What is done so far will be lost." : "It has not been saved or exported yet."
        alert.addButton(withTitle: action)
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }
}
