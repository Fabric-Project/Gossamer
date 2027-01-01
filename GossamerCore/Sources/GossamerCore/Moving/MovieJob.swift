#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation
    import Metal
    import simd

    /// A few movies of the same moment in, moving splat out. Runs on the caller's thread; `report` may throw to stop.
    public final class MovieJob
    {
        public let movies: MovieSet, settings: MovieSettings
        /// The moving splat's own frames. Every camera's nearest frames are used.
        public let frameCount: Int, frameRate: Double
        private let gpu: GPU, processor: ImageProcessor, finder: CameraFinder, people: People, moving: MovingGPU
        private var rooms: [MovieSet.Room] = [], estimate: Estimate
        private let known: Reconstruction?
        /// Seconds per part so far, and what was found along the way.
        public private(set) var timings: [(part: String, seconds: Double)] = [], log: [String] = []

        /// With `known` cameras, those are used instead of looking for them.
        public init(device: MTLDevice, movies: MovieSet, cameraModel: URL, settings: MovieSettings = MovieSettings(), known: Reconstruction? = nil)
            throws
        {
            gpu = try GPU(device: device)
            processor = try ImageProcessor(gpu: gpu)
            var finding = CameraFinder.Settings()
            finding.matches = settings.matches
            finding.retries = settings.retries
            finder = try CameraFinder(device: device, model: cameraModel, settings: finding, isNeeded: known == nil)
            people = try People(gpu: gpu)
            moving = try MovingGPU(gpu: gpu)
            self.movies = movies
            self.settings = settings
            self.known = known
            (frameCount, frameRate) = Self.frames(movies, settings)
            guard frameCount >= 2 else
            {
                throw GossamerError.scene("the movies end before the part that was chosen")
            }
            estimate = Self.estimate(movies, settings, isPlaced: known != nil)
        }

        private static func frames(_ movies: MovieSet, _ settings: MovieSettings) -> (count: Int, rate: Double)
        {
            let rate = frameRate(movies.frameRates, limit: settings.frameRate)
            return (Int(max(min(settings.length, movies.length - settings.start), 0) * rate + 0.01), rate)
        }

        /// That of the slowest movie, so that no moment is seen by only some of the cameras
        static func frameRate(_ rates: [Double], limit: Double?) -> Double
        {
            let slowest = rates.min()!
            return limit.map { slowest / max(1, (slowest / $0).rounded()) } ?? slowest
        }

        /// How many frames per second it trains on.
        public static func frameRate(movies: MovieSet, settings: MovieSettings) -> Double
        {
            frames(movies, settings).rate
        }

        private static func estimate(_ movies: MovieSet, _ settings: MovieSettings, isPlaced: Bool) -> Estimate
        {
            let photos = Double(frames(movies, settings).count * movies.movies.count)
            let count = Double(movies.movies.count)
            let placing = min(photos / 2, 240)
            return Estimate(planned: [
                settings.camerasMove ? 5 + 0.12 * placing : 1.5 * count + (isPlaced ? 0 : 1.9 * count * (count - 1)), 8 + 0.06 * photos,
                24 * Double(settings.training.steps) / 1000 * Estimate.splatTime(settings.training)
            ]) // Each camera is compared with each other one
        }

        /// How many frames of all movies it trains on.
        public static func frameCount(movies: MovieSet, settings: MovieSettings) -> Int
        {
            frames(movies, settings).count * movies.movies.count
        }

        /// Seconds the whole job will take, before it starts.
        public static func estimate(movies: MovieSet, settings: MovieSettings, isPlaced: Bool = false) -> Double
        {
            estimate(movies, settings, isPlaced: isPlaced).total
        }

        /// Bytes that the frames take while training, if they are as large as `still`.
        public static func memory(movies: MovieSet, settings: MovieSettings, still: PhotoInfo) -> Int
        {
            let scale = settings.longestSide.map { min(1, Double($0) / Double(max(still.width, still.height))) } ?? 1
            // They are also kept at half and quarter size.
            return Int(
                Double(frames(movies, settings).count * movies.movies.count * still.width * still.height * 4) * scale * scale * 1.3125)
        }

        private func report(_ step: MovieStep, _ fraction: Double, to body: (MovieProgress) throws -> Void) throws
        {
            try body(MovieProgress(step: step, fraction: fraction, remaining: estimate.remaining(step.rawValue, fraction)))
        }

        /// Step 1. In the result, photos are movies.
        public func findCameras(_ report: (MovieProgress) throws -> Void = { _ in }) throws -> Reconstruction
        {
            try self.report(.findingCameras, 0, to: report)
            if settings.camerasMove
            {
                return try findPaths(report)
            }
            let start = Date()
            if rooms.isEmpty
            {
                rooms = try movies.emptyRooms(people: people, moving)
            }
            timings = [("empty rooms", Date().timeIntervalSince(start))]
            if let known
            {
                return try use(known)
            }
            let found = try finder.find(movies, rooms: rooms) { try self.report(.findingCameras, 0.15 + 0.85 * $0, to: report) }
            timings += finder.timings
            log = finder.log
            return found
        }

        /// Where each camera was at each frame
        private func findPaths(_ report: (MovieProgress) throws -> Void) throws -> Reconstruction
        {
            if let known, !known.paths.isEmpty
            {
                return known
            }
            let seconds = (0..<frameCount).map { settings.start + Double($0) / frameRate }
            // Also if it fails, for then it is what tells why.
            defer {
                timings = finder.timings
                log = finder.log
            }
            return try withoutActuallyEscaping(report) { report in
                try finder.findPaths(movies, at: seconds) { try self.report(.findingCameras, $0, to: report) }
            }
        }

        /// Cameras from a file are compared with the empty rooms first. Those that were found here fit already.
        private func use(_ known: Reconstruction) throws -> Reconstruction
        {
            let photos = PhotoSet(rooms.map(\.info), decoded: rooms.map(\.photo), processor: processor)
            let start = Date()
            let found =
                try known.needsCheck
                ? CameraCheck(gpu: gpu).run(known, slanted: true) { chosen in
                    var images: [PixelImage] = []
                    try photos.resized(chosen, longestSide: CameraCheck.size) { images += $0.map(\.image) }
                    return images
                } : known
            timings.append(("check cameras", Date().timeIntervalSince(start)))
            return found
        }

        /// The movies to keep out of training: all lenses of the camera closest to the others, or none if the settings don't ask for it or too few would
        /// be left.
        public func heldOut(_ found: Reconstruction) -> Set<Int>
        {
            guard settings.holdsOut else
            {
                return []
            }
            return Self.heldOut(found.shots.map { (movies.movies[$0.photo], $0.camera.position) }, of: movies.movies)
        }

        static func heldOut(_ placed: [(movie: URL, position: SIMD3<Float>)], of movies: [URL]) -> Set<Int>
        {
            var places: [URL: SIMD3<Float>] = [:]
            for (movie, position) in placed where places[movie] == nil
            {
                places[movie] = position
            }
            guard places.count >= 4 else
            {
                return []
            }
            func distance(_ movie: URL) -> Float
            {
                places.values.reduce(0) { $0 + simd_distance($1, places[movie]!) }
            }
            let chosen = placed.map(\.movie).min { distance($0) < distance($1) }
            return Set(movies.indices.filter { movies[$0] == chosen })
        }

        /// Step 2: the frames without their lens's distortion, their depth, and points to start from. Some frames of `holdOut` movies are returned
        /// instead: they take no part in training, nor in anything it starts from.
        public func makeTrainer(_ all: Reconstruction, holdOut: Set<Int> = [], _ report: (MovieProgress) throws -> Void = { _ in }) throws
            -> (trainer: Trainer, held: [HeldOutFrame])
        {
            try self.report(.preparing, 0, to: report)
            if rooms.isEmpty, all.paths.isEmpty
            {
                rooms = try movies.emptyRooms(people: people, moving)
            }
            let infos = try rooms.isEmpty ? movies.stills(at: settings.start) : rooms.map(\.info)
            let tools = MoviePreparation.Tools(gpu: gpu, processor: processor, people: people, moving: moving)
            var settings = settings
            settings.training.learnsTiming = settings.training.learnsTiming ?? !movies.sharesClock
            let preparation = try MoviePreparation(
                movies, all, infos, rooms, holdOut: holdOut, settings: settings, frameCount: frameCount, frameRate: frameRate, tools: tools)
            rooms = []
            preparation.standingRooms = try findStandingRooms(all)
            defer {
                timings += preparation.timings
                log += preparation.log
            }
            let ready = try preparation.makeTrainer { try self.report(.preparing, $0, to: report) }
            ready.trainer.origin = all.origin
            return ready
        }

        /// If only some cameras moved
        private func findStandingRooms(_ all: Reconstruction) throws -> [Int: MovieSet.Room]
        {
            let standing = all.paths.indices.filter { all.paths[$0].isStanding }
            guard !standing.isEmpty else
            {
                return [:]
            }
            return Dictionary(uniqueKeysWithValues: zip(standing, try movies.only(standing).emptyRooms(people: people, moving)))
        }

        /// Step 3. `report` runs between iterations, where it may also draw.
        public func train(_ trainer: Trainer, _ report: (MovieProgress, TrainingProgress) throws -> Void = { _, _ in }) throws
        {
            let start = Date()
            try trainer.train { p in
                try self.report(.training, Estimate.trainingTime(Double(p.iteration) / Double(p.iterations))) { try report($0, p) }
            }
            timings.append(("train", Date().timeIntervalSince(start)))
            if let delays = trainer.timing?.delays
            {
                log.append("cameras later than thought, in ms: " + delays.map { String(format: "%.1f", $0 * 1000) }.joined(separator: " "))
            }
        }
    }
#endif
