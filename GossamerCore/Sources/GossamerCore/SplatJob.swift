import Foundation
import Metal
import simd

/// What the user can choose.
public struct SplatSettings: Sendable {
    /// Longest side in pixels of the photos to train on, nil for full size. Larger is sharper, slower and takes more memory.
    /// Finding cameras does not depend on it.
    public var longestSide: Int? = 1600
    /// How many details are compared to find the cameras.
    public var matches = MatchCount.fast
    /// How often photos that could not be tied to the rest are placed again.
    public var retries = 1
    public var training = { var o = TrainingOptions(); o.learnsCameras = true; return o }()
    /// How many photos the network looks at to guess the first cameras, or nil for what suits it
    public var core: Int?
    /// Longest side of the photos in which details are compared
    public var matchingSize = 1600
    /// Movies of Gossamer Capture bring LiDAR's depth along. It adds points to start from, and keeps splats where it saw a surface.
    public var usesLidar = true
    /// How much it counts if splats are nearer or farther than LiDAR says, see `TrainingOptions.depth`
    public var lidarWeight: Float = 0.5
    /// The same movies tell how the phone was turned, which helps to find the cameras.
    public var usesMotion = true
    /// Whether to start from where the phone found itself to be, which skips the network
    public var usesPoses = true
    /// Keeps some photos out of training, to see how well the splat shows views it never learned from
    public var holdsOut = false
    public init() {}

    /// For an iPhone, where an app gets about 3 GB of memory
    public static var phone: SplatSettings {
        var settings = SplatSettings()
        (settings.longestSide, settings.core, settings.matchingSize, settings.training.mostSplats) = (960, 32, 1200, 500_000)
        return settings
    }
}

public enum SplatStep: Int, CaseIterable, Sendable { case findingCameras, placingPhotos, training }

public struct SplatProgress: Sendable {
    public var step: SplatStep
    /// Share of the step that is done.
    public var fraction: Double
    /// Seconds until the splat is done, as far as can be told.
    public var remaining: Double
}

/// A photo that was left out of training, to compare with a render.
public struct HeldPhoto: Sendable {
    public var image: PixelImage
    public var camera: Camera
    /// For `Trainer.render`
    public var lens: Int
    public var exposure: Float
    var part = PPISP.Part()
}

/// Photos in, splat out. Runs on the caller's thread; `report` may throw to stop.
public final class SplatJob {
    public let photos: PhotoSet
    public let settings: SplatSettings
    private let gpu: GPU
    private let finder: CameraFinder
    /// Available after `findCameras`.
    public private(set) var reconstruction: Reconstruction?
    /// Seconds per part so far, and what was found along the way.
    public private(set) var timings: [(part: String, seconds: Double)] = []
    public var log: [String] { finder.log + lidarLog }
    private var lidarLog: [String] = []
    public var guesses: [(photo: Int, camera: Camera)] { finder.guesses }

    public init(device: MTLDevice, photos: [PhotoInfo], model: URL, settings: SplatSettings = SplatSettings()) throws {
        gpu = try GPU(device: device)
        self.settings = settings
        self.photos = PhotoSet(photos, processor: try ImageProcessor(gpu: gpu))
        var finding = CameraFinder.Settings()
        (finding.matches, finding.retries, finding.core, finding.matchingSize) = (settings.matches, settings.retries, settings.core, settings.matchingSize)
        finding.usesMotion = settings.usesMotion
        finding.usesPoses = settings.usesMotion && settings.usesPoses
        finder = try CameraFinder(device: device, model: model, settings: finding, photos: photos)
        estimate = Estimate(photos: photos, longestSide: settings.longestSide, matches: settings.matches, training: settings.training)
    }

    private var estimate: Estimate

    /// Steps 1 and 2. The result does not depend on the training size, so it can be reused. `watch` sees the
    /// cameras as they are found.
    public func findCameras(_ report: @escaping (SplatProgress) throws -> Void = { _ in }, watch: ((PreviewScene) -> Void)? = nil) throws -> Reconstruction {
        let found = try finder.find(photos, guessing: { try report(self.estimate.progress(.findingCameras, $0)) },
                                    placing: { try report(self.estimate.progress(.placingPhotos, $0)) }, watch: watch)
        timings = finder.timings
        reconstruction = found
        return found
    }

    /// The photos to keep out of training: every 8th placed one of each camera, or none if the settings don't ask for it.
    public func heldOut(_ found: Reconstruction) -> Set<Int> {
        guard settings.holdsOut else { return [] }
        let lenses = PhotoInfo.lenses(photos.infos), placed = found.shots.map(\.photo).sorted()
        let photosOfLens = Dictionary(grouping: PhotoInfo.wholePhotos(photos.infos, among: placed), by: { lenses[$0[0]] })
        return Set(photosOfLens.values.flatMap { wholePhotos in wholePhotos.indices.filter { $0 % 8 == 4 }.flatMap { wholePhotos[$0] } })
    }

    /// A trainer for the photos whose cameras are known, with their lenses corrected. `holdOut` photos are prepared too, but
    /// left out of training.
    public func makeTrainer(_ found: Reconstruction, holdOut: Set<Int> = []) throws -> (trainer: Trainer, held: [HeldPhoto]) {
        let start = Date()
        let shots = Dictionary(uniqueKeysWithValues: found.shots.map { ($0.photo, $0) })
        let ideal = shots.mapValues { $0.distortion == Distortion() ? $0.camera : $0.distortion.corrected($0.camera) }
        var ready: [TrainingPhoto] = [], held: [HeldPhoto] = []
        let lidar = settings.usesLidar ? try Lidar(photos.infos, found, ideal: ideal) : nil
        var pictures: [Int: PixelImage] = [:] // Of those with depth
        let lenses = PhotoInfo.lenses(photos.infos), stated = found.shots.compactMap { photos.infos[$0.photo].exposure }
        let usual = stated.reduce(0, +) / Double(max(stated.count, 1)), tells = stated.count == found.shots.count
        var sources: [String: Int] = [:]
        try photos.process(found.shots.map(\.photo), lens: { shots[$0]!.fisheye }, { i in
            let shot = shots[i]!, size = self.photos.size(i, longestSide: self.settings.longestSide)
            let view: ImageProcessor.View = shot.distortion == Distortion() ? .crop(origin: .zero, size: [Float(shot.camera.width), Float(shot.camera.height)])
                : .corrected(camera: shot.camera, distortion: shot.distortion, ideal: ideal[i]!)
            return (view, size.width, size.height)
        }) { batch in
            for (i, image) in batch {
                let camera = ideal[i]!.resized(width: image.width, height: image.height)
                let exposure = tells ? Float(self.photos.infos[i].exposure! - usual) : 0
                let info = self.photos.infos[i], fisheye = shots[i]!.fisheye.map { (side: info.cut!.side, lens: $0) }
                if holdOut.contains(i) { held.append(HeldPhoto(image: image, camera: camera, lens: lenses[i], exposure: exposure, part: fisheye.map { .init(camera, $0.side, of: $0.lens) } ?? .init())); continue }
                let source = sources[info.source] ?? sources.count
                sources[info.source] = source
                if lidar?.maps[i] != nil { pictures[i] = image }
                ready.append(TrainingPhoto(image: image, camera: camera, lens: lenses[i], exposure: exposure, gain: shots[i]!.gain, source: source, fisheye: fisheye))
            }
        }
        photos.forget()
        guard ready.count >= 2 else { throw GossamerError.scene("Gossamer could place too few of these photos. Take more of them, with a small step between one and the next") }
        var options = settings.training, points = found.points, maps: [DepthMap] = []
        if let lidar, !pictures.isEmpty {
            // Most splats should still go where photos ask for them.
            let measured = lidar.points(pictures, limit: min(options.splats ?? 450_000, options.mostSplats ?? .max) / 3)
            (points, options.depth) = (points + measured, settings.lidarWeight)
            maps = pictures.keys.sorted().map { lidar.maps[$0]! }
            lidarLog = [String(format: "LiDAR: \(maps.count) maps, %.3f units per meter, \(measured.count) points besides \(found.points.count) matched ones", lidar.scale)
                + (lidar.contradicting > 0 ? ", \(lidar.contradicting) maps left out that contradict the others" : "")]
        }
        let trainer = try Trainer(gpu: gpu, photos: ready, splats: initialSplats(points), motion: nil, depths: maps, options: options)
        timings.append(("prepare photos", Date().timeIntervalSince(start)))
        return (trainer, held)
    }

    /// Step 3. `report` runs between iterations, where it may also draw.
    public func train(_ trainer: Trainer, _ report: (SplatProgress, TrainingProgress) throws -> Void = { _, _ in }) throws {
        let start = Date()
        try trainer.train { p in try report(self.estimate.progress(.training, Estimate.trainingTime(Double(p.iteration) / Double(p.iterations))), p) }
        timings.append(("train", Date().timeIntervalSince(start)))
    }

    /// Seconds the whole job will take, before it starts.
    public static func estimate(photos: [PhotoInfo], settings: SplatSettings) -> Double {
        Estimate(photos: photos, longestSide: settings.longestSide, matches: settings.matches, training: settings.training).total
    }
}

/// Guesses how long each step takes from measurements on an M1 Max, then corrects itself by how long steps really take.
struct Estimate {
    private(set) var planned: [Double]
    private var spent: [Double]
    private var current: Int?
    private var began = Date()

    /// Seconds for each step
    init(planned: [Double]) { (self.planned, spent) = (planned, planned.map { _ in 0 }) }

    init(photos: [PhotoInfo], longestSide: Int?, matches: MatchCount = .fast, training: TrainingOptions = TrainingOptions()) {
        let n = Double(photos.count), core = min(n, Double(VGGTMu.typicalCount))
        func megapixels(_ limit: Int?) -> Double {
            photos.map { p in
                let scale = limit.map { min(1, Double($0) / Double(max(p.width, p.height))) } ?? 1
                return Double(p.width * p.height) * scale * scale / 1e6
            }.reduce(0, +) / max(n, 1)
        }
        // Comparing more details takes longer, but small photos don't have more.
        let more = min(max((megapixels(1600) - 0.5) / 1.4, 0), 1) * (matches == .fast ? 0 : matches == .balanced ? 0.12 : 0.3)
        self.init(planned: [0.5 + 0.02 * n + 0.028 * core, 2 + (0.06 + 0.07 * megapixels(1600) + more) * n, (11.5 + 8.5 * megapixels(longestSide)) * Double(training.steps) / 1000 * Self.splatTime(training)])
    }

    /// How much longer training takes with this many splats than with as many as the photos ask for.
    static func splatTime(_ training: TrainingOptions) -> Double {
        let splats = training.splats.map { Double($0) / 900_000 } ?? TrainingOptions.splatShare(density: training.density)
        return pow(splats, splats < 1 ? 0.24 : 0.4)
    }

    /// Share of the training time that is over after a share of the iterations. Those in the middle take longest: all four photos of a batch are
    /// large by then, and there are more splats than at first.
    static func trainingTime(_ share: Double) -> Double {
        let after = [0, 0.09, 0.215, 0.43, 0.81, 1], place = min(max(share, 0), 1) * 5, i = min(Int(place), 4)
        return after[i] + (after[i + 1] - after[i]) * (place - Double(i))
    }

    var total: Double { planned.reduce(0, +) }

    mutating func progress(_ step: SplatStep, _ fraction: Double, now: Date = Date()) -> SplatProgress {
        SplatProgress(step: step, fraction: fraction, remaining: remaining(step.rawValue, fraction, now: now))
    }

    /// Seconds until all is done, with this share of step `i` behind.
    mutating func remaining(_ i: Int, _ fraction: Double, now: Date = Date()) -> Double {
        if i != current {
            if let current { spent[current] = now.timeIntervalSince(began) }
            (current, began) = (i, now)
        }
        let elapsed = now.timeIntervalSince(began)
        // Trust this step's own pace more the further it is.
        let pace = fraction > 0.02 ? elapsed / fraction : planned[i], length = max(planned[i] * (1 - fraction) + pace * fraction, elapsed)
        // Later steps are off by about as much as this Mac was so far.
        let before = planned[..<i].reduce(0, +), speed = i > 0 ? spent[..<i].reduce(0, +) / before : 1
        let later = planned[(i + 1)...].reduce(0, +) * min(max(speed, 0.2), 5)
        return max(length * (1 - fraction), 0) + later
    }
}
