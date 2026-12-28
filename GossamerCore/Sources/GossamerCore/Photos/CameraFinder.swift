import Foundation
import Metal
import simd

/// Where each photo was taken and what its lens did, plus the points that tie them together. Everything training needs
/// besides the photos, at any size.
public struct Reconstruction: Sendable {
    public struct Shot: Sendable {
        /// Index of the photo.
        public var photo: Int
        /// In pixels of the full upright photo. The lens bends light by `distortion` on top.
        public var camera: Camera
        public var distortion: Distortion
        /// The lens that took the whole photo, if this is a flat part of a fisheye photo. `distortion` is none then.
        public var fisheye: Fisheye?
        /// What to multiply the photo's light by to match the exposure and white balance of the others.
        public var gain = SIMD3<Float>.one
        /// How many points hold the photo in place. For movies, how many matches with the others.
        public var support = 0
    }

    public var shots: [Shot]
    public var points: [ColmapScene.Point]
    /// Photos whose place could not be found.
    public var leftOut: [LeftOut]
    /// Median distance in pixels between a detail and where its point projects, in photos of at most 1600 pixels.
    public var medianError: Float
    /// With less support than this, a camera is in doubt.
    var leastSupport = 30

    /// How much the photos' brightness was evened out at most, as a share. 0 if they agreed already.
    public var largestColorChange: Float { shots.map { simd_reduce_max(simd_max($0.gain, 1 / $0.gain)) - 1 }.max() ?? 0 }
    /// Why a photo that was used may still harm the splat.
    public enum Doubt: Sendable, Equatable {
        /// Few points hold it in place, so it may be slightly off.
        case fewPoints
        /// Far brighter or darker than the others. Evening that out costs detail.
        case exposure
    }

    public func doubt(_ shot: Shot) -> Doubt? {
        let usual = shots.map(\.support).sorted()[shots.count / 2]
        if shot.support < max(usual / 5, leastSupport) { return .fewPoints }
        return simd_reduce_max(simd_max(shot.gain, 1 / shot.gain)) > 2 ? .exposure : nil
    }

    public var unplaced: [Int] { leftOut.map(\.photo) }
    /// The farthest any pixel moves when the lenses are corrected, as a share of the photo's width. 0 if none needs it.
    public var largestCorrection: Float { shots.map { $0.distortion == Distortion() ? 0 : $0.distortion.largestShift($0.camera) / Float($0.camera.width) }.max() ?? 0 }
}

/// A photo that the splat can't learn from, and why.
public struct LeftOut: Sendable, Equatable {
    public enum Reason: Sendable, Equatable {
        /// Blurred, dark, or of something plain.
        case noDetail
        /// No other photo shows the same things.
        case noMatches
        /// It overlaps with other photos, but those are left out too: nothing ties them to the rest.
        case onlyMatchesLeftOut
        /// It has things in common with the rest, but they fit no single place, as when things look alike.
        case unclear
    }

    public var photo: Int
    public var reason: Reason
}

/// Finds the cameras of photos that nothing is known about.
///
/// A network guesses the cameras of all photos, or of 100 evenly spaced ones, and tells which photos look alike. Matching details between those
/// makes the cameras exact, and places all other photos.
public final class CameraFinder {
    public struct Settings: Sendable {
        /// How many photos the network places, or nil for what suits it, and how many partners each photo is compared with.
        public var core: Int?, neighbors = 24
        /// Longest side of the photos in which details are matched.
        public var matchingSize = 1600
        public var matches = MatchCount.fast
        /// How often photos that could not be tied to the rest are placed again.
        public var retries = 1
        /// Whether to go by how the phone was turned, which movies of Gossamer Capture tell.
        public var usesMotion = true
        /// Whether to start from where the phone found itself to be while it filmed, instead of asking the network.
        public var usesPoses = true
        public init() {}
    }

    private let load: () throws -> VGGTMu
    /// Only while it is needed, for it takes gigabytes.
    private var network: VGGTMu?
    private let refiner: CameraRefiner
    private let settings: Settings
    /// Seconds per part of the last call, and what was found along the way.
    public private(set) var timings: [(part: String, seconds: Double)] = [], log: [String] = []
    /// The network's cameras of the last call, in pixels of the full photos.
    public private(set) var guesses: [(photo: Int, camera: Camera)] = []

    /// Starts reading the model in the background, if `photos` need it.
    public init(device: MTLDevice, model: URL, settings: Settings = Settings(), size: Int = 256, photos: [PhotoInfo] = []) throws {
        load = { try VGGTMu(device: device, weights: model, size: size) }
        network = settings.usesPoses && Self.areFromOneTake(photos) ? nil : try load()
        refiner = try CameraRefiner(device: device)
        self.settings = settings
    }

    /// `guessing` and `placing` get the share of each half that is done, and may throw to stop. `watch` sees what is known so far, whenever
    /// that improves.
    public func find(_ photos: PhotoSet, guessing: @escaping (Double) throws -> Void = { _ in }, placing: @escaping (Double) throws -> Void = { _ in },
                     watch: ((PreviewScene) -> Void)? = nil) throws -> Reconstruction {
        var note: [String] = [], best: (found: Reconstruction, timings: [(part: String, seconds: Double)], log: [String])?
        if settings.usesPoses, Self.areFromOneTake(photos.infos) {
            let start = Date(), sensed = Sensed.read(photos.infos, poses: true), poses = sensed.compactMap { $0?.pose }, seconds = Date().timeIntervalSince(start)
            if poses.count == sensed.count, Set(poses.map(\.stretch)).count == 1 {
                // The network is slower, but doesn't lose its way.
                do {
                    let found = try find(photos, sensed: sensed, poses: poses, guessing: guessing, placing: placing, watch: watch)
                    timings.insert(("poses", seconds), at: 0)
                    if found.shots.count * 4 >= photos.infos.count * 3 { return found }
                    best = (found, timings, log)
                    note = ["from the phone's poses, only \(found.shots.count) of \(photos.infos.count) photos could be placed, so the network is asked"]
                } catch is GossamerError { note = ["the phone's poses don't hold together, so the network is asked"] }
            } else { note = ["the phone lost its way, so the network is asked"] }
        }
        do {
            let found = try find(photos, sensed: settings.usesMotion ? Sensed.read(photos.infos) : photos.infos.map { _ in nil }, poses: nil, guessing: guessing, placing: placing, watch: watch)
            log = note + log
            if found.shots.count >= best?.found.shots.count ?? 0 { return found }
            note.append("the network places only \(found.shots.count)")
        } catch let error as GossamerError { if best == nil { throw error } }
        (timings, log) = (best!.timings, note + best!.log)
        return best!.found
    }

    /// Whether all are frames of one movie of Gossamer Capture that tells how the phone moved
    private static func areFromOneTake(_ photos: [PhotoInfo]) -> Bool {
        guard let first = photos.first, first.capture?.hasMotion == true else { return false }
        return photos.allSatisfy { $0.url == first.url && $0.time != nil && $0.cut == nil }
    }

    private func find(_ photos: PhotoSet, sensed: [Sensed?], poses: [Sensed.Pose]?, guessing: @escaping (Double) throws -> Void, placing: @escaping (Double) throws -> Void,
                      watch: ((PreviewScene) -> Void)?) throws -> Reconstruction {
        let infos = photos.infos, all = Array(infos.indices)
        guard infos.count >= 3 else { throw GossamerError.scene("Gossamer needs at least 3 photos") }
        (timings, log) = ([], [])
        var seen: (chosen: [Int], embeddings: [[Float]])?
        if let poses { guesses = poses.enumerated().map { ($0, $1.camera) } } else { seen = try guess(photos, guessing) }
        let sizes = all.map { photos.size($0, longestSide: settings.matchingSize) } // At which details are matched
        func scale(_ i: Int) -> Float { min(1, Float(settings.matchingSize) / Float(infos[i].cut?.largest ?? 1)) } // Of parts
        // Of a panorama or fisheye photo, the network places the front. The other sides follow from it.
        var rigs: [String: Int] = [:]
        let rigOf = infos.map { info -> Int? in
            guard info.cut != nil else { return nil }
            rigs[info.source] = rigs[info.source] ?? rigs.count
            return rigs[info.source]
        }
        let (lenses, focals) = Self.lenses(infos, guesses)
        var shots = all.map { i -> CameraRefiner.Shot in
            let (w, h) = (infos[i].width, infos[i].height)
            let cut = infos[i].cut, whole = Camera(focal: focals[i], center: cut?.center ?? [Float(w) / 2, Float(h) / 2], width: w, height: h)
            return .init(url: infos[i].url, start: nil, guess: whole.resized(width: sizes[i].width, height: sizes[i].height), lens: lenses[i], rig: rigOf[i],
                         turn: cut?.side.turn ?? matrix_identity_float3x3, fisheye: cut?.fisheye?.scaled(scale(i)))
        }
        for i in all { shots[i].sensed = sensed[i] }
        for (i, camera) in guesses { shots[i].start = camera.resized(width: sizes[i].width, height: sizes[i].height) }
        let fronts = Dictionary(uniqueKeysWithValues: guesses.compactMap { i, _ in rigOf[i].map { ($0, shots[i].start!) } })
        for i in all { // The front is not turned
            guard let rig = rigOf[i], let front = fronts[rig] else { continue }
            let turn = shots[i].turn, rows = (turn * simd_float3x3(rows: [front.rotation.0, front.rotation.1, front.rotation.2])).transpose
            shots[i].start = Camera(rotation: (rows[0], rows[1], rows[2]), translation: turn * front.translation, focal: shots[i].guess.focal, center: shots[i].guess.center,
                                    width: shots[i].guess.width, height: shots[i].guess.height)
        }

        func show(_ cameras: [(photo: Int, camera: Camera)], _ points: [ColmapScene.Point]) {
            guard let watch, poses == nil || !points.isEmpty, let scene = Self.preview(cameras, points, down: poses == nil ? nil : [0, 0, -1]) else { return }
            watch(scene)
        }
        show(guesses, [])
        let pairs = seen.map { CameraRefiner.similar($0.embeddings, core: $0.chosen, neighbors: settings.neighbors, apart: rigOf) }
            ?? CameraRefiner.overlapping(guesses.map(\.camera), Self.surfaces(poses!), neighbors: settings.neighbors)
        let found = try refiner.refine(shots, pairs: pairs, bends: true, count: settings.matches, retries: poses == nil ? settings.retries : 0, progress: placing, watch: { cameras, points in
            show(all.compactMap { i in cameras[i].map { (i, $0) } }, points)
        }) { try photos.resized(all, longestSide: self.settings.matchingSize, $0) }
        timings += refiner.timings
        log = refiner.log
        let down = TurnGuide(sensed, all.map { i in found.photos.firstIndex(of: i).map { found.views[$0].camera } }).down
        let level = Self.leveling(found.views.map(\.camera), found.points.map(\.position), down: down)
        let result = found.photos.enumerated().map { k, i -> Reconstruction.Shot in
            .init(photo: i, camera: level.applied(to: found.views[k].camera).resized(width: infos[i].width, height: infos[i].height), distortion: found.distortions[k],
                  fisheye: found.fisheyes[k].map { var lens = $0.scaled(1 / scale(i)); (lens.width, lens.height) = (infos[i].lens.width, infos[i].lens.height); return lens },
                  gain: found.gains[k], support: found.support[k])
        }
        let points = found.points.map { point in var p = point; p.position = level.applied(to: p.position); return p }
        return Reconstruction(shots: result, points: points, leftOut: found.leftOut, medianError: found.medianError)
    }

    /// Points about where the things are that the cameras see
    private static func surfaces(_ poses: [Sensed.Pose]) -> [SIMD3<Float>] {
        poses.flatMap { pose -> [SIMD3<Float>] in
            let c = pose.camera, back = simd_float3x3(c.matrix).transpose
            return (0..<16).map { k in
                let at = SIMD2(Float(k % 4) + 0.5, Float(k / 4) + 0.5) / 4 * SIMD2(Float(c.width), Float(c.height))
                return c.position + back * (SIMD3((at - c.center) / c.focal, 1) * pose.distance)
            }
        }
    }

    private func add(_ part: String, _ seconds: Double) {
        if let i = timings.firstIndex(where: { $0.part == part }) { timings[i].seconds += seconds } else { timings.append((part, seconds)) }
    }

    /// Asks the network for the cameras of some photos, which go to `guesses`, and for what each photo looks like.
    private func guess(_ photos: PhotoSet, _ guessing: @escaping (Double) throws -> Void) throws -> (chosen: [Int], embeddings: [[Float]]) {
        let infos = photos.infos, n = infos.count, all = Array(infos.indices)
        // Of a panorama or fisheye photo, only the front
        let able = all.filter { infos[$0].cut.map { $0.side == .front } ?? true }
        var clock = Date()
        func lap(_ part: String) { add(part, Date().timeIntervalSince(clock)); clock = Date() }

        // The network sees all photos in the most common shape. Others lose their outer parts.
        let shapes = Dictionary(grouping: able.map { infos[$0] }) { SIMD2($0.width, $0.height) }
        let common = shapes.max { ($0.value.count, $0.key.x) < ($1.value.count, $1.key.x) }!.key
        var running = Optional(try network ?? load())
        network = nil
        let input = running!.inputSize(width: common.x, height: common.y), limits = VGGTMu.shapes
        let shape = min(max(Double(common.y) / Double(common.x), limits.lowerBound), limits.upperBound)
        let crops = infos.map { VGGTMu.crop(width: $0.width, height: $0.height, to: input, shape: shape) }
        var images: [PixelImage] = []
        try photos.process(all, { (.crop(origin: crops[$0].origin, size: crops[$0].size), input.width, input.height) }) { batch in
            try guessing(0.1 * Double(images.count) / Double(n))
            images += batch.map(\.image)
        }
        lap("read photos")
        let core = min(settings.core ?? VGGTMu.typicalCount, able.count), chosen = (0..<core).map { able[$0 * able.count / core] }
        try Interruption.check()
        let (predictions, embeddings) = try running!.predict(images, chosen: chosen) { try guessing(0.1 + 0.9 * $0) }
        for part in running!.timings { add(part.part, part.seconds) }
        running = nil
        images = []

        // From the network's image to the whole photo
        guesses = zip(chosen, predictions).map { i, p in
            let info = infos[i]
            return (i, Camera(rotation: p.camera.rotation, translation: p.camera.translation,
                              focal: p.camera.focal * crops[i].size / SIMD2(Float(input.width), Float(input.height)),
                              center: [Float(info.width) / 2, Float(info.height) / 2], width: info.width, height: info.height))
        }
        return (chosen, embeddings)
    }

    #if os(macOS) // Moving splats are only made on Macs.
    /// How often whoever moves is matched between movies
    private static let moments = 16

    /// In 9 sets of 4 cameras of one dance, all that were more than 4 px off had less than 1300 matches, and all others more than 1500.
    private static let enoughMatches = 1400

    /// Finds the cameras of movies of the same moment. They must stand still, and may be few and far apart. What they see without whoever
    /// moves holds them together. In the result, photos are movies.
    public func find(_ movies: MovieSet) throws -> Reconstruction {
        try find(movies, rooms: movies.emptyRooms(people: People(gpu: refiner.gpu), MovingGPU(gpu: refiner.gpu)))
    }

    /// `progress` runs from 0 to 1.
    func find(_ movies: MovieSet, rooms: [MovieSet.Room], _ progress: (Double) throws -> Void = { _ in }) throws -> Reconstruction {
        guard movies.movies.count >= 3 else { throw GossamerError.scene("Gossamer needs at least 3 movies") }
        (timings, log) = ([], [])
        var clock = Date()
        func lap(_ part: String) { add(part, Date().timeIntervalSince(clock)); clock = Date() }
        let gpu = refiner.gpu, infos = rooms.map(\.info), all = Array(infos.indices)
        let photos = PhotoSet(infos, decoded: rooms.map(\.photo), processor: try ImageProcessor(gpu: gpu))
        let seen = try movies.moments(Self.moments, like: infos, device: gpu.device)
        lap("moments")
        try progress(0.15)
        // The network's guesses differ from moment to moment, and now and then one is far off.
        _ = try guess(photos) { _ in }
        var candidates: [[Camera]] = [guesses.map(\.camera)]
        for moment in stride(from: 0, to: seen.count, by: 2).map({ seen[$0] }) {
            _ = try guess(PhotoSet(infos, decoded: moment, processor: photos.processor)) { _ in }
            candidates.append(guesses.map(\.camera))
        }
        clock = Date()

        let size = settings.matchingSize, finder = try FeatureFinder(gpu: gpu)
        let contrast: Float = 0.0015 // An empty room has little noise, being the middle of many frames
        var empty: [PixelImage] = []
        try photos.resized(all, longestSide: size) { empty += $0.map(\.image) }
        var features = [try finder.find(empty, limit: 16384, contrast: contrast, slanted: true)]
        // Whoever moves is where a moment differs from the empty room.
        for moment in seen {
            var images: [PixelImage] = []
            try PhotoSet(infos, decoded: moment, processor: photos.processor).resized(all, longestSide: size) { images += $0.map(\.image) }
            features.append(try finder.find(images, limit: 16384, contrast: contrast, slanted: true) { images[$0].differs(from: empty[$0], at: $1) })
        }
        gpu.forget()
        lap("features")
        try progress(0.4)
        let sizes = all.map { photos.size($0, longestSide: size) }
        let starts = candidates.map { cameras in zip(cameras, sizes).map { $0.resized(width: $1.width, height: $1.height) } }
        var solver = try FixedCameraRefiner(starts, features: features, gpu: gpu)
        defer {
            let still = features[0].map { "\($0.count)" }, moving = all.map { i in "\(features.dropFirst().map { $0[i].count }.reduce(0, +))" }
            log = ["features: " + still.joined(separator: " ") + ", moving: " + moving.joined(separator: " ")] + solver.log
        }
        let found = try solver.refine { try progress(0.4 + 0.6 * $0) }
        lap("cameras")

        // Points without distortion, from what two or more cameras see
        let room = features[0]
        let ideal = all.map { i in
            let c = found.cameras[i], bend = found.distortions[i]
            return room[i].positions.map { bend.undo(($0 - c.center) / c.focal) * c.focal + c.center }
        }
        let still = found.matches.map { $0.filter { $0.moment == 0 }.map { FeatureMatcher.Match(a: $0.a, b: $0.b, angle: 0) } }
        let tracks = try CameraRefiner.triangulate(CameraRefiner.tracks(room, ideal, found.pairs, still), found.cameras, limit: 2).compactMap { $0 }
        guard tracks.count >= 20 else { throw GossamerError.scene("Gossamer couldn't work out where these cameras stood") }
        let support = all.map { i in zip(found.pairs, found.matches).reduce(0) { $0 + ($1.0.0 == i || $1.0.1 == i ? $1.1.count : 0) } }
        var errors: [Float] = [], depths: [Float] = []
        var points = tracks.map { track, position in
            var color = SIMD3<Float>.zero
            for o in track.observations {
                let c = found.cameras[o.photo]
                errors.append(CameraRefiner.error(c, position, o.position))
                depths.append(simd_dot(c.rotation.2, position) + c.translation.z)
                color += SIMD3<Float>(o.color)
            }
            return ColmapScene.Point(position: position, color: SIMD3<UInt8>(color / Float(track.observations.count)))
        }
        let gains = ColorMatch.gains(all.count, tracks.map(\.0))
        let scale = 5 / PoseComparison.median(depths), down = TurnGuide(Sensed.read(infos), found.cameras).down
        let level = Self.leveling(found.cameras, points.map(\.position), down: down)
        let place = Similarity(scale: scale, rotation: level.rotation, translation: level.translation * scale)
        for i in points.indices { points[i].position = place.applied(to: points[i].position) }
        return Reconstruction(shots: all.map { i in
            .init(photo: i, camera: place.applied(to: found.cameras[i]).resized(width: infos[i].width, height: infos[i].height), distortion: found.distortions[i], gain: gains[i], support: support[i])
        }, points: points, leftOut: [], medianError: PoseComparison.median(errors), leastSupport: Self.enoughMatches)
    }
    #endif

    /// Upright, and about where and as large as the result will be, so that the view stays steady while it is worked on.
    private static func preview(_ cameras: [(photo: Int, camera: Camera)], _ points: [ColmapScene.Point], down: SIMD3<Float>? = nil) -> PreviewScene? {
        guard cameras.count >= 2 else { return nil }
        let own = cameras.map(\.camera), focus = Orbit(at: own[0], among: own).target
        var level = leveling(own, points.isEmpty ? [focus] : points.map(\.position), down: down)
        let some = stride(from: 0, to: points.count, by: max(points.count / 200, 1)).map { points[$0].position }
        // Without knowing which camera sees which point, distances to all of them are close enough.
        let depths = own.flatMap { c in some.isEmpty ? [simd_distance(c.position, focus)] : [PoseComparison.median(some.map { simd_distance(c.position, $0) })] }
        let scale = 5 / max(PoseComparison.median(depths), 1e-6)
        level = Similarity(scale: scale, rotation: level.rotation, translation: level.translation * scale)
        return PreviewScene(shots: cameras.map { .init(photo: $0.photo, camera: level.applied(to: $0.camera)) },
                            points: points.map { var p = $0; p.position = level.applied(to: p.position); return p })
    }

    /// A number per photo that says which lens took it, and a guess of its focal lengths in pixels.
    static func lenses(_ infos: [PhotoInfo], _ guesses: [(photo: Int, camera: Camera)]) -> (numbers: [Int], focals: [SIMD2<Float>]) {
        let numbers = PhotoInfo.lenses(infos)
        func diagonal(_ i: Int) -> Float { simd_length(SIMD2(Float(infos[i].width), Float(infos[i].height))) }
        // Focal length over image diagonal, and over what the file says it is for a full-frame camera.
        let relative = guesses.map { ($0.camera.focal.x + $0.camera.focal.y) / 2 / diagonal($0.photo) }
        let corrections = zip(guesses, relative).compactMap { guess, value -> Float? in
            let stated = infos[guess.photo].lens.focalLength35
            return stated > 0 ? value / Float(stated) : nil
        }
        let focals = infos.indices.map { i -> SIMD2<Float> in
            if let cut = infos[i].cut { return SIMD2(repeating: cut.focal) }
            let own = zip(guesses, relative).filter { numbers[$0.0.photo] == numbers[i] }.map(\.1), stated = infos[i].lens.focalLength35
            let value = !own.isEmpty ? PoseComparison.median(own) : stated > 0 && !corrections.isEmpty ? Float(stated) * PoseComparison.median(corrections)
                : PoseComparison.median(relative)
            return SIMD2(repeating: value * diagonal(i))
        }
        return (numbers, focals)
    }

    /// Turns a scene so that up in the photos is up in it (-y, as in COLMAP's cameras), with its middle at the origin.
    /// `down` is what phones measured, if they did.
    private static func leveling(_ cameras: [Camera], _ points: [SIMD3<Float>], down: SIMD3<Float>? = nil) -> Similarity {
        let down = down ?? cameras.map(\.rotation.1).reduce(.zero, +) / Float(cameras.count)
        // Photos taken in all directions have no common up.
        let turn = simd_length(down) > 0.3 ? simd_quatf(from: simd_normalize(down), to: [0, 1, 0]) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let middle = SIMD3((0..<3).map { k in PoseComparison.median(points.map { $0[k] }) })
        return Similarity(scale: 1, rotation: turn, translation: -turn.act(middle))
    }
}
