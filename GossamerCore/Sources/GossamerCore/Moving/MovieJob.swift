#if os(macOS) // Moving splats are only made on Macs.
import AVFoundation
import Metal
import simd

public struct MovieSettings: Sendable {
    /// Which part of the movies to use, in seconds since the last of them starts.
    public var start = 0.0, length = 2.0
    /// Movies with more frames per second leave some out. Between frames, the splat moves smoothly at any rate.
    public var frameRate = 30.0
    /// Longest side in pixels of the frames to train on, nil for full size.
    public var longestSide: Int? = 1920
    public var training = TrainingOptions()
    /// Movies of Gossamer Capture bring LiDAR's depth along, which is more exact than what a network sees.
    public var usesLidar = true

    public init() { (training.steps, training.learnsCameras, training.fade, training.depth) = (3000, true, 0.997, 0.5) }

    /// Few cameras see anything that moves, so each frame is looked at more often than photos are: 3000 steps for 2 s of 4 cameras.
    public static let usualStepsPerFrame = 12.5, mostStepsPerFrame = 25.0
}

public enum MovieStep: Int, CaseIterable, Sendable { case findingCameras, preparing, training }

public struct MovieProgress: Sendable {
    public var step: MovieStep
    /// Share of the step that is done.
    public var fraction: Double
    /// Seconds until the splat is done, as far as can be told.
    public var remaining: Double
}

/// A few movies of the same moment in, moving splat out. Runs on the caller's thread; `report` may throw to stop.
public final class MovieJob {
    public let movies: MovieSet, settings: MovieSettings
    /// The moving splat's own frames. Every camera's nearest frames are used.
    public let frameCount: Int, frameRate: Double
    private let gpu: GPU, processor: ImageProcessor, finder: CameraFinder, people: People, moving: MovingGPU
    private var rooms: [MovieSet.Room] = [], estimate: Estimate
    /// Seconds per part so far, and what was found along the way.
    public private(set) var timings: [(part: String, seconds: Double)] = [], log: [String] = []

    /// Points on whoever moves are looked for this often, and there are at most this many each time and in all.
    private static let pointInterval = 0.1, pointsEach = 20_000, pointsInAll = 400_000

    public init(device: MTLDevice, movies: MovieSet, cameraModel: URL, settings: MovieSettings = MovieSettings()) throws {
        gpu = try GPU(device: device)
        processor = try ImageProcessor(gpu: gpu)
        finder = try CameraFinder(device: device, model: cameraModel)
        people = try People(gpu: gpu)
        moving = try MovingGPU(gpu: gpu)
        (self.movies, self.settings) = (movies, settings)
        (frameCount, frameRate) = Self.frames(movies, settings)
        guard frameCount >= 2 else { throw GossamerError.scene("the movies end before the part that was chosen") }
        estimate = Self.estimate(movies, settings)
    }

    private static func frames(_ movies: MovieSet, _ settings: MovieSettings) -> (count: Int, rate: Double) {
        let own = movies.frameRates.min()!, rate = own / max(1, (own / settings.frameRate).rounded())
        return (Int(max(min(settings.length, movies.length - settings.start), 0) * rate + 0.01), rate)
    }

    private static func estimate(_ movies: MovieSet, _ settings: MovieSettings) -> Estimate {
        let photos = Double(frames(movies, settings).count * movies.movies.count), count = Double(movies.movies.count)
        return Estimate(planned: [1.5 * count + 1.9 * count * (count - 1), 8 + 0.06 * photos, 24 * Double(settings.training.steps) / 1000 * Estimate.splatTime(settings.training)]) // Each camera is compared with each other one
    }

    /// How many frames of all movies it trains on.
    public static func frameCount(movies: MovieSet, settings: MovieSettings) -> Int { frames(movies, settings).count * movies.movies.count }

    /// Seconds the whole job will take, before it starts.
    public static func estimate(movies: MovieSet, settings: MovieSettings) -> Double { estimate(movies, settings).total }

    /// Bytes that the frames take while training, if they are as large as `still`.
    public static func memory(movies: MovieSet, settings: MovieSettings, still: PhotoInfo) -> Int {
        let scale = settings.longestSide.map { min(1, Double($0) / Double(max(still.width, still.height))) } ?? 1
        // They are also kept at half and quarter size.
        return Int(Double(frames(movies, settings).count * movies.movies.count * still.width * still.height * 4) * scale * scale * 1.3125)
    }

    private func report(_ step: MovieStep, _ fraction: Double, to body: (MovieProgress) throws -> Void) throws {
        try body(MovieProgress(step: step, fraction: fraction, remaining: estimate.remaining(step.rawValue, fraction)))
    }

    /// Step 1. In the result, photos are movies.
    public func findCameras(_ report: (MovieProgress) throws -> Void = { _ in }) throws -> Reconstruction {
        try self.report(.findingCameras, 0, to: report)
        let start = Date()
        if rooms.isEmpty { rooms = try movies.emptyRooms(people: people, moving) }
        timings = [("empty rooms", Date().timeIntervalSince(start))]
        let found = try finder.find(movies, rooms: rooms) { try self.report(.findingCameras, 0.15 + 0.85 * $0, to: report) }
        timings += finder.timings
        log = finder.log
        return found
    }

    /// Step 2: the frames without their lens's distortion, their depth, and points to start from. Some frames of `holdOut` movies are returned
    /// instead: they take no part in training, nor in anything it starts from.
    public func makeTrainer(_ all: Reconstruction, holdOut: Set<Int> = [], _ report: (MovieProgress) throws -> Void = { _ in }) throws -> (trainer: Trainer, held: [HeldOutFrame]) {
        var found = all
        found.shots.sort { !holdOut.contains($0.photo) && holdOut.contains($1.photo) }
        let used = found.shots.count { !holdOut.contains($0.photo) }
        guard used >= 3 else { throw GossamerError.scene("Gossamer needs at least 3 movies") }
        var clock = Date()
        func lap(_ part: String) { timings.append((part, Date().timeIntervalSince(clock))); clock = Date() }
        try self.report(.preparing, 0, to: report)
        if rooms.isEmpty { rooms = try movies.emptyRooms(people: people, moving) }
        let ideal = found.shots.map { $0.distortion.corrected($0.camera) }
        /// Pictures of the camera of one shot, as if its lens was perfect
        func corrected(_ i: Int, _ pictures: [DecodedPhoto], _ size: (width: Int, height: Int), filter: ImageProcessor.Filter = .bicubic) throws -> [PixelImage] {
            let shot = found.shots[i], view = ImageProcessor.View.corrected(camera: shot.camera, distortion: shot.distortion, ideal: ideal[i])
            return try processor.process(pictures.map { ($0, view, size.width, size.height) }, filter: filter)
        }
        func size(_ i: Int, _ limit: Int?) -> (width: Int, height: Int) {
            let (w, h) = (ideal[i].width, ideal[i].height), scale = limit.map { min(1, Double($0) / Double(max(w, h))) } ?? 1
            return (max(1, Int((Double(w) * scale).rounded())), max(1, Int((Double(h) * scale).rounded())))
        }

        // Frames, and silhouettes of some of them
        let every = max(1, Int((Self.pointInterval * frameRate).rounded())), keys = Array(stride(from: 0, to: frameCount, by: every)), atOnce = 12
        var photos: [TrainingPhoto] = [], held: [HeldOutFrame] = [], silhouettes = [[VisualHull.Silhouette]](repeating: [], count: keys.count)
        let ranges = stride(from: 0, to: frameCount, by: atOnce).map { $0..<min($0 + atOnce, frameCount) }
        nonisolated(unsafe) let device = gpu.device
        let movies = movies, rooms = rooms, begin = settings.start, frameRate = frameRate, shots = found.shots
        let smallRooms = try shots.indices.map { try corrected($0, [rooms[shots[$0].photo].photo], size($0, VisualHull.longestSide), filter: .triangle)[0] }
        // Animals and machines only show in how they differ from the room.
        let findsPeople = rooms.count { $0.hasPeople } * 2 > rooms.count
        log.append("silhouettes of " + (findsPeople ? "people" : "whatever differs from the empty room")
            + ", room never seen: " + rooms.map { String(format: "%.1f%%", 100 * Double($0.hidden.count { $0 == 1 }) / Double($0.hidden.count)) }.joined(separator: " "))
        let network = try RoomDepth(device: gpu.device), inputs = (0..<used).map { network.inputSize(width: ideal[$0].width, height: ideal[$0].height) }
        /// Depth at the moments that also have silhouettes
        var frameMaps: [[DepthMap]] = []
        /// When each camera took them, in seconds of its movie
        var frameTimes: [[Double]] = []
        func depth(_ views: [(picture: PixelImage, camera: Camera)]) throws -> [DepthMap] {
            zip(views, try network.predict(views)).map { DepthMap(camera: $0.camera, values: $1) }
        }
        // About 1 GB of frames wait in all, and at least a few of each movie.
        let queues = try shots.map { shot in
            let info = rooms[shot.photo].info, room = 1 << 30 / (shots.count * info.width * info.height * 4)
            return try FrameQueue(info, at: (0..<self.frameCount).map { movies.frameTime(shot.photo, begin + Double($0) / frameRate) }, capacity: min(max(room, 4), 2 * atOnce), device: device)
        }
        for queue in queues { queue.start() }
        for (done, range) in ranges.enumerated() {
            try self.report(.preparing, 0.8 * Double(done) / Double(ranges.count), to: report)
            try autoreleasepool {
                let read = try Movie.wait {
                    try await withThrowingTaskGroup(of: (Int, [FrameQueue.Frame]).self) { group in
                        for (i, queue) in queues.enumerated() { group.addTask { (i, try await queue.next(range.count)) } }
                        return try await group.reduce(into: [[FrameQueue.Frame]](repeating: [], count: queues.count)) { $0[$1.0] = $1.1 }
                    }
                }
                func time(_ i: Int, _ k: Int) -> Float { Float(read[i][k].start - movies.starts[shots[i].photo] - begin) }
                let chosen = range.filter { $0 % every == 0 }
                var unused: [(image: PixelImage, camera: Camera)] = []
                for i in shots.indices {
                    let training = size(i, settings.longestSide)
                    for (k, image) in try corrected(i, read[i].map(\.photo), training).enumerated() {
                        var camera = ideal[i].resized(width: training.width, height: training.height)
                        camera.time = time(i, k)
                        if i < used { photos.append(TrainingPhoto(image: image, camera: camera, lens: i, gain: shots[i].gain)) } else { unused.append((image, camera)) }
                    }
                }
                let small = try shots.indices.map { i in
                    try corrected(i, chosen.map { read[i][$0 - range.lowerBound].photo }, size(i, VisualHull.longestSide), filter: .triangle)
                }
                if settings.training.depth > 0 {
                    let pictures = try (0..<used).map { i in try corrected(i, chosen.map { read[i][$0 - range.lowerBound].photo }, inputs[i]) }
                    for (k, frame) in chosen.enumerated() {
                        frameTimes.append((0..<used).map { read[$0][frame - range.lowerBound].start })
                        frameMaps.append(try depth((0..<used).map { i in
                            var camera = ideal[i].resized(width: inputs[i].width, height: inputs[i].height)
                            camera.time = time(i, frame - range.lowerBound)
                            return (pictures[i][k], camera)
                        }))
                    }
                }
                let pictures = chosen.indices.flatMap { k in small.map { $0[k] } }
                let masks = findsPeople ? try people.masks(pictures.map { ($0.pixels, $0.width, $0.height) }) : []
                let made = try moving.silhouettes(pictures.indices.map { (pictures[$0], smallRooms[$0 % shots.count], findsPeople ? masks[$0] : nil) }, findsPeople: findsPeople)
                for (k, frame) in chosen.enumerated() {
                    let views = made[k * shots.count..<(k + 1) * shots.count]
                    silhouettes[frame / every] = Array(views.prefix(used))
                    for (i, silhouette) in views.dropFirst(used).enumerated() {
                        let one = unused[i * range.count + frame - range.lowerBound]
                        held.append(HeldOutFrame(movie: shots[used + i].photo, image: one.image, camera: one.camera, silhouette: silhouette))
                    }
                }
            }
        }
        lap("read frames")

        try self.report(.preparing, 0.85, to: report)
        // The room
        /// Where nobody ever saw the room, from 0 to 1 across and down
        func isHidden(_ i: Int) -> @Sendable (SIMD2<Float>) -> Bool {
            let (own, bend, seen, w, h) = (shots[i].camera, shots[i].distortion, rooms[shots[i].photo], ideal[i].width, ideal[i].height)
            return { at in
                let place = bend.apply((at * SIMD2(Float(w), Float(h)) - ideal[i].center) / ideal[i].focal) * own.focal + own.center
                guard place.x >= 0, place.y >= 0, place.x < Float(own.width), place.y < Float(own.height) else { return false }
                return seen.hidden[Int(place.y) * own.width + Int(place.x)] == 1
            }
        }
        let views = try (0..<used).map { i in
            (picture: try corrected(i, [rooms[shots[i].photo].photo], inputs[i])[0], camera: ideal[i].resized(width: inputs[i].width, height: inputs[i].height))
        }
        var maps = try depth(views)
        log.append(String(format: "depth of the room times %.3f to match the points", DepthMap.fit(&maps, to: found.points.map(\.position))))
        // The network knows shapes, and LiDAR how far away they are.
        let captures = settings.usesLidar ? try concurrentMap(used) { i in try CaptureFile(movies.movies[shots[i].photo]).flatMap { $0.depth == nil ? nil : $0 } } : []
        let still = try concurrentMap(captures.count) { i -> DepthMap? in
            let start = movies.starts[shots[i].photo], times = (0..<20).map { CMTime(seconds: start + (Double($0) + 0.5) * movies.length / 20, preferredTimescale: 60000) }
            return try captures[i].flatMap { Lidar.still(try $0.depths(at: times).compactMap { $0 }) }.flatMap { Lidar.map($0, shots[i], ideal: ideal[i]) }
        }
        let measured = Dictionary(uniqueKeysWithValues: still.enumerated().compactMap { i, map in map.map { (i, $0) } })
        let lidar = measured.isEmpty ? nil : try Lidar(measured, points: found.points.map(\.position))
        if let lidar {
            for (i, map) in lidar.maps { let hidden = isHidden(i); maps[i].ground(on: map) { !hidden($0) } }
            log.append(String(format: "LiDAR of \(lidar.maps.count) cameras, %.3f units per meter, \(lidar.contradicting) left out", lidar.scale))
        } else if !measured.isEmpty { log.append("LiDAR left out, for it doesn't fit the points") }
        let room = DepthMap.thinned(maps.indices.flatMap { i in maps[i].points(views[i].picture, isHidden: isHidden(i)) })
        log.append("points in the room: \(found.points.count) matched, \(room.count) from depth")
        let outlines = silhouettes, raw = frameMaps, roomMaps = maps, hiding = (0..<used).map { isHidden($0) }
        let depthTimes = frameTimes, pictures = try concurrentMap(captures.count) { i in
            lidar?.maps[i] == nil ? [] : try captures[i]!.depths(at: depthTimes.map { CMTime(seconds: $0[i], preferredTimescale: 600_000) })
        }
        frameMaps = try concurrentMap(raw.count) { k in
            var own = raw[k]
            DepthMap.fit(&own, to: roomMaps) { i, at in outlines[k][i][at] == 0 && !hiding[i](at) }
            if let lidar {
                for i in lidar.maps.keys {
                    guard let picture = pictures[i][k], var map = Lidar.map(picture, shots[i], ideal: ideal[i]) else { continue }
                    // Whoever is in front of something too close is closer still.
                    for p in map.values.indices { map.values[p] = measured[i]!.values[p].isFinite && !lidar.maps[i]!.values[p].isFinite ? .infinity : map.values[p] * lidar.scale }
                    own[i].ground(on: map)
                }
            }
            for i in own.indices { own[i].markPeople { outlines[k][i][core: $0] == 1 } }
            return own
        }
        let losses = try moving.dropContradictions(&frameMaps), lost = (0..<used).map { i in losses.reduce(0) { $0 + $1[i] } / Float(max(losses.count, 1)) }
        log.append("depth that other cameras contradict: " + lost.map { String(format: "%.0f%%", $0 * 100) }.joined(separator: " "))
        lap("depth")

        // Whoever moves
        let hull = VisualHull((0..<used).map { let s = size($0, VisualHull.longestSide); return ideal[$0].resized(width: s.width, height: s.height) }, around: found.points.map(\.position))
        let limit = min(Self.pointsEach, Self.pointsInAll / keys.count)
        let bodies = try hull.surfaces(outlines, limit: limit, moving)
        let shares = (0..<used).map { i in outlines.map { 100 * Double($0[i].mask.count { $0 == 1 }) / Double($0[i].mask.count) }.sorted()[outlines.count / 2] }
        log.append("silhouettes cover " + shares.map { String(format: "%.0f%%", $0) }.joined(separator: " ") + " of the pictures")
        silhouettes = []
        var points = zip(keys, bodies).flatMap { key, body in body.map { MovingScene.Point(position: $0.position, color: $0.color, time: Float(Double(key) / frameRate)) } }
        log.append("points on whoever moves: " + bodies.map { "\($0.count)" }.joined(separator: " "))
        lap("moving points")

        points += (found.points + room).map { .init(position: $0.position, color: $0.color, time: nil) }

        self.rooms = []
        let scene = MovingScene(points: points, pointInterval: Float(Double(every) / frameRate), frameCount: frameCount, frameRate: frameRate)
        let trainer = try Trainer(gpu: gpu, scene: scene, photos: photos, depths: frameMaps.flatMap { $0 }, options: settings.training)
        lap("start training")
        return (trainer, held)
    }

    /// Step 3. `report` runs between iterations, where it may also draw.
    public func train(_ trainer: Trainer, _ report: (MovieProgress, TrainingProgress) throws -> Void = { _, _ in }) throws {
        let start = Date()
        try trainer.train { p in try self.report(.training, Estimate.trainingTime(Double(p.iteration) / Double(p.iterations))) { try report($0, p) } }
        timings.append(("train", Date().timeIntervalSince(start)))
    }
}

/// What a camera saw that took no part in training.
public struct HeldOutFrame {
    public let movie: Int, image: PixelImage, camera: Camera
    let silhouette: VisualHull.Silhouette

    /// PSNR of a render where somebody moves, or nil if nobody does.
    public func movingPSNR(_ render: Photo) -> Double? {
        let photo = image.photo
        var sum = 0, count = 0
        for y in 0..<photo.height {
            let row = y * silhouette.height / photo.height * silhouette.width
            for x in 0..<photo.width where silhouette.mask[row + x * silhouette.width / photo.width] == 1 {
                let i = 4 * (y * photo.width + x)
                for c in i..<i + 3 { let d = Int(photo.rgba[c]) - Int(render.rgba[c]); sum += d * d }
                count += 3
            }
        }
        return count == 0 ? nil : 10 * log10(255 * 255 / max(Double(sum) / Double(count), 1e-3))
    }
}
#endif
