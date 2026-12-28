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
        /// Seconds per part so far, and what was found along the way.
        public private(set) var timings: [(part: String, seconds: Double)] = [], log: [String] = []

        public init(device: MTLDevice, movies: MovieSet, cameraModel: URL, settings: MovieSettings = MovieSettings()) throws
        {
            gpu = try GPU(device: device)
            processor = try ImageProcessor(gpu: gpu)
            finder = try CameraFinder(device: device, model: cameraModel)
            people = try People(gpu: gpu)
            moving = try MovingGPU(gpu: gpu)
            self.movies = movies
            self.settings = settings
            (frameCount, frameRate) = Self.frames(movies, settings)
            guard frameCount >= 2 else
            {
                throw GossamerError.scene("the movies end before the part that was chosen")
            }
            estimate = Self.estimate(movies, settings)
        }

        private static func frames(_ movies: MovieSet, _ settings: MovieSettings) -> (count: Int, rate: Double)
        {
            let own = movies.frameRates.min()!
            let rate = own / max(1, (own / settings.frameRate).rounded())
            return (Int(max(min(settings.length, movies.length - settings.start), 0) * rate + 0.01), rate)
        }

        private static func estimate(_ movies: MovieSet, _ settings: MovieSettings) -> Estimate
        {
            let photos = Double(frames(movies, settings).count * movies.movies.count)
            let count = Double(movies.movies.count)
            return Estimate(planned: [
                1.5 * count + 1.9 * count * (count - 1), 8 + 0.06 * photos,
                24 * Double(settings.training.steps) / 1000 * Estimate.splatTime(settings.training)
            ]) // Each camera is compared with each other one
        }

        /// How many frames of all movies it trains on.
        public static func frameCount(movies: MovieSet, settings: MovieSettings) -> Int
        {
            frames(movies, settings).count * movies.movies.count
        }

        /// Seconds the whole job will take, before it starts.
        public static func estimate(movies: MovieSet, settings: MovieSettings) -> Double
        {
            estimate(movies, settings).total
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
            let start = Date()
            if rooms.isEmpty
            {
                rooms = try movies.emptyRooms(people: people, moving)
            }
            timings = [("empty rooms", Date().timeIntervalSince(start))]
            let found = try finder.find(movies, rooms: rooms) { try self.report(.findingCameras, 0.15 + 0.85 * $0, to: report) }
            timings += finder.timings
            log = finder.log
            return found
        }

        /// Step 2: the frames without their lens's distortion, their depth, and points to start from. Some frames of `holdOut` movies are returned
        /// instead: they take no part in training, nor in anything it starts from.
        public func makeTrainer(_ all: Reconstruction, holdOut: Set<Int> = [], _ report: (MovieProgress) throws -> Void = { _ in }) throws
            -> (trainer: Trainer, held: [HeldOutFrame])
        {
            try self.report(.preparing, 0, to: report)
            if rooms.isEmpty
            {
                rooms = try movies.emptyRooms(people: people, moving)
            }
            let tools = MoviePreparation.Tools(gpu: gpu, processor: processor, people: people, moving: moving)
            let preparation = try MoviePreparation(
                movies, all, rooms, holdOut: holdOut, settings: settings, frameCount: frameCount, frameRate: frameRate, tools: tools)
            rooms = []
            defer {
                timings += preparation.timings
                log += preparation.log
            }
            return try preparation.makeTrainer { try self.report(.preparing, $0, to: report) }
        }

        /// Step 3. `report` runs between iterations, where it may also draw.
        public func train(_ trainer: Trainer, _ report: (MovieProgress, TrainingProgress) throws -> Void = { _, _ in }) throws
        {
            let start = Date()
            try trainer.train { p in
                try self.report(.training, Estimate.trainingTime(Double(p.iteration) / Double(p.iterations))) { try report($0, p) }
            }
            timings.append(("train", Date().timeIntervalSince(start)))
        }
    }
#endif
