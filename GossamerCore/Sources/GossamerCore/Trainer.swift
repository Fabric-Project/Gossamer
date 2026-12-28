import Dispatch
import Foundation
import Metal
import simd

public struct TrainingOptions: Sendable {
    public var loss = LossWeights(l1: 0, l2: 6, dssim: 1)
    /// See `RenderSettings.coverage`.
    public var coverage: Float = 0.7
    public var seed: UInt64 = 0
    /// At least the 1000 of InstantGS. With more, every phase gets longer by as much.
    public var steps = 1000
    /// Learns what the cameras did to the light, so that the splats show none of it. See `PPISP`.
    public var learnsCameras = false
    /// The highest degree of spherical harmonics, from 0 for colors that look the same from everywhere to 3.
    public var degree = 3
    /// How many splats to aim for, or nil for as many as the photos ask for.
    public var splats: Int?
    /// From 0 to 1: a quarter to four times as many splats as the photos ask for, which is 0.5. Goes no further than memory allows.
    public var density = 0.5
    /// Never more splats than this, whatever the photos ask for. A phone has less memory than the system says.
    public var mostSplats: Int?
    /// Multiplies a splat's opacity each time a view sees it, so that only splats the photos keep asking for stay. Helps where cameras
    /// are few; 4C4D uses about 0.997.
    public var fade: Float = 1
    /// How much it counts if splats are nearer or farther than depth maps say, where there are any
    public var depth: Float = 0
    public init() {}

    /// Steps per photo that show each photo 14 times. Quality still improves up to 50 times, but gets worse at 180.
    public static let usualStepsPerPhoto = 4.0, mostStepsPerPhoto = 14.0
    public static func steps(photos: Int, perPhoto: Double = usualStepsPerPhoto) -> Int {
        min(max(Int((Double(photos) * perPhoto / 100).rounded()) * 100, 1000), 10_000)
    }
    /// How often training looks at each photo.
    public static func looks(steps: Int, photos: Int) -> Double { Double(steps) * Schedule.photosPerIteration / Double(max(photos, 1)) }
    /// How many times as many splats as the photos ask for.
    public static func splatShare(density: Double) -> Double { pow(4, 2 * min(max(density, 0), 1) - 1) }

    public var renderSettings: RenderSettings {
        var settings = RenderSettings()
        settings.coverage = coverage
        return settings
    }
}

public struct TrainingProgress: Sendable {
    public var iteration, iterations, splatCount: Int
    public var seconds: Double
    /// Mean of the last iterations, for one alone depends on which photos it saw. Rises when the photos get larger, as they then show more.
    public var loss: Double
}

/// A photo to learn from, with the camera that took it. Both have the same size, and the photo no lens distortion.
struct TrainingPhoto: Sendable {
    var image: PixelImage
    var camera: Camera
    /// Photos of the same lens have the same number.
    var lens = 0
    /// In stops, compared with the other photos. 0 if unknown.
    var exposure: Float = 0
    /// What to multiply its light by to match the other photos, as far as known.
    var gain = SIMD3<Float>.one
    /// Parts of one photo have the same number, counted from 0. Nil if all are whole.
    var source: Int?
    /// Which part it is, if that photo was taken with a fisheye lens
    var fisheye: (side: Panorama.Side, lens: Fisheye)?
}

/// Fits splats to posed photos with the InstantGS schedule.
public final class Trainer {
    private struct Target {
        var photo, lens: Int
        var exposure: Float
        var camera: Camera
        var pixels: MTLBuffer
        var part = PPISP.Part()
    }

    public let options: TrainingOptions
    let gpu: GPU
    let rasterizer: Rasterizer
    private let processor: ImageProcessor
    let state: TrainingState
    private let loss: Loss
    private let optimizer: Optimizer
    private let detail: Detail
    /// One per iteration so far, except the one the GPU works on
    private var losses: [Double] = []
    private var lastBatch = 0
    private let schedule: Schedule
    private let radius: Float
    /// Every photo at 1/1, 1/2 and 1/4 size.
    private let targets: [[Target]]
    /// Nearness that some cameras should see, see `Loss.encodeDepthGradient`, and what it is multiplied by
    private let depths: [(target: Target, nearness: Float)]
    /// How many splats to aim for, once known
    private var goal: Int?
    private let most: Int
    /// How many there were after the last restructuring
    private var restructured = 0
    private var random: SeededRandom
    private var stack: [Int] = []
    private var averages: MTLBuffer?
    /// If `learnsCameras`
    let cameras: PPISP?
    private let fisheyeLenses: Set<Int>
    private var controllers: [Int: PPISPController] = [:]
    private var lensNumbers: [PhotoInfo.Lens: Int] = [:]

    /// Learns from the scene's training photos at full size.
    public convenience init(device: MTLDevice, scene: ColmapScene, options: TrainingOptions = TrainingOptions()) throws {
        let gpu = try GPU(device: device), infos = try scene.train.map { try PhotoInfo($0.url) }, photos = try PhotoSet(infos, processor: ImageProcessor(gpu: gpu), room: 0)
        let lenses = PhotoInfo.lenses(infos)
        var loaded: [TrainingPhoto] = []
        try photos.resized(Array(scene.train.indices), longestSide: nil) { loaded += $0.map { TrainingPhoto(image: $0.image, camera: scene.train[$0.photo].camera, lens: lenses[$0.photo]) } }
        try self.init(gpu: gpu, photos: loaded, points: scene.points, options: options)
        for (info, number) in zip(infos, lenses) { lensNumbers[info.lens] = number }
    }

    convenience init(gpu: GPU, photos: [TrainingPhoto], points: [ColmapScene.Point], options: TrainingOptions) throws {
        try self.init(gpu: gpu, photos: photos, splats: initialSplats(points), motion: nil, options: options)
    }

    init(gpu: GPU, photos: [TrainingPhoto], splats: [Splat], motion: [Motion]?, depths maps: [DepthMap] = [], options: TrainingOptions) throws {
        self.options = options
        goal = options.splats.map { min($0, options.mostSplats ?? .max) }
        most = options.mostSplats ?? .max
        schedule = Schedule(iterations: max(options.steps, 1000), maxDegree: min(max(options.degree, 0), 3))
        self.gpu = gpu
        processor = try ImageProcessor(gpu: gpu)
        rasterizer = try Rasterizer(gpu: gpu)
        loss = try Loss(gpu: gpu)
        optimizer = try Optimizer(gpu: gpu)
        detail = try Detail(gpu: gpu)
        radius = ColmapScene.radius(of: photos.map(\.camera))
        random = SeededRandom(state: options.seed)
        let images = photos.map(\.image), levels = [images, try processor.shrink(images, by: 2), try processor.shrink(images, by: 4)]
        targets = photos.indices.map { i in
            levels.map { level in
                let camera = photos[i].camera.resized(width: level[i].width, height: level[i].height)
                return Target(photo: photos[i].source ?? i, lens: photos[i].lens, exposure: photos[i].exposure, camera: camera, pixels: level[i].pixels,
                              part: photos[i].fisheye.map { PPISP.Part(camera, $0.side, of: $0.lens) } ?? PPISP.Part())
            }
        }
        // Parts of one photo share its exposure and colors.
        var whole: [Int: TrainingPhoto] = [:]
        for (i, photo) in photos.enumerated() where whole[photo.source ?? i] == nil { whole[photo.source ?? i] = photo }
        let wholes = whole.keys.sorted().map { whole[$0]! }
        cameras = options.learnsCameras ? try PPISP(gpu: gpu, lenses: wholes.map(\.lens), start: wholes.flatMap { PPISP.photo(matching: $0.gain) }) : nil
        fisheyeLenses = Set(photos.filter { $0.fisheye != nil }.map(\.lens))
        depths = try options.depth > 0 ? maps.compactMap { map in
            guard let (values, nearness) = map.target() else { return nil }
            guard let buffer = gpu.device.makeBuffer(bytes: values, length: values.count * 4) else { throw GossamerError.gpu("no memory for depth") }
            return (Target(photo: 0, lens: 0, exposure: 0, camera: map.camera, pixels: buffer), nearness)
        } : []
        state = try TrainingState(device: gpu.device, geometry: splats.flatMap(\.floats), rest: nil, motion: motion, step: 0)
    }

    public var splatCount: Int { state.model.count }

    /// Milliseconds of GPU time per stage so far. Only recorded while training with `profile`.
    public var stageMilliseconds: [String: Double] {
        gpu.timings.reduce(into: [:]) { $0[$1.stage, default: 0] += $1.seconds * 1000 }
    }

    /// `progress` may throw to stop, or call `draw` or `render`. `profile` runs every stage on its own to time it, which slows
    /// training down.
    public func train(profile: Bool = false, progress: (TrainingProgress) throws -> Void = { _ in }) throws {
        gpu.isDeferred = !profile
        defer { gpu.isDeferred = false }
        let start = Date()
        for i in 1..<schedule.iterations {
            try autoreleasepool { try step(i) } // Or replaced buffers stay until training ends
            try progress(TrainingProgress(iteration: i, iterations: schedule.iterations, splatCount: splatCount, seconds: Date().timeIntervalSince(start), loss: meanLoss(20)))
        }
        try gpu.commit(wait: true)
        noteLoss()
        applyAverages()
    }

    /// Mean loss of the last `count` iterations.
    public func meanLoss(_ count: Int = 100) -> Double { losses.suffix(count).reduce(0, +) / Double(max(min(losses.count, count), 1)) }

    /// Reads the loss of the last batch. The GPU must be idle.
    private func noteLoss() {
        guard lastBatch > 0 else { return }
        losses.append(Double(loss.takeTotal()) / Double(lastBatch))
        lastBatch = 0
    }

    private func step(_ i: Int) throws {
        let level = schedule.downscale(i).trailingZeroBitCount
        let batch = nextBatch(schedule.batch(i)).map { targets[$0][level] }
        let settings = options.renderSettings
        let depth = depths.randomElement(using: &random), slots = batch.count + (depth == nil ? 0 : 1)
        var passes = try batch.enumerated().map { slot, target in
            try rasterizer.encodeProjection(state.model, camera: target.camera, degree: schedule.degree(i), settings: settings,
                                            slot: slot, slots: slots)
        }
        if let depth {
            var settings = settings
            (settings.background, settings.nearness) = (.zero, depth.nearness)
            passes.append(try rasterizer.encodeProjection(state.model, camera: depth.target.camera, degree: 0, settings: settings, slot: batch.count, slots: slots))
        }
        try gpu.commit(wait: true)
        noteLoss()
        lastBatch = batch.count
        cameras?.update(rate: schedule.cameraRate(i))
        let collects = schedule.collectsDensityStatistics(i)
        for (slot, target) in batch.enumerated() {
            let image = try rasterizer.encodeRender(&passes[slot])
            let (width, height) = (target.camera.width, target.camera.height)
            let photo = try cameras.map { try $0.encodeDevelop(image, $0.settings(photo: target.photo, lens: target.lens), width: width, height: height, part: target.part) } ?? image
            var gradient = try loss.encodeGradient(image: photo, target: target.pixels, width: width, height: height, weights: options.loss)
            if let cameras { gradient = try cameras.encodeGradient(image, gradient, photo: target.photo, lens: target.lens, width: width, height: height, part: target.part) }
            _ = try rasterizer.encodeBackward(passes[slot], image: image, imageGradient: gradient, slots: slots, statistics: collects)
            if schedule.collectsDetailStatistics(i) {
                let map = try detail.encodeMap(target.pixels, width: target.camera.width, height: target.camera.height)
                try detail.encodeStatistics(state, pass: passes[slot], rasterizer: rasterizer, map: map, imageGradient: gradient,
                                            seed: UInt32.random(in: 0...UInt32.max, using: &random))
            }
        }
        if let target = depth?.target {
            let image = try rasterizer.encodeRender(&passes[batch.count])
            let gradient = try loss.encodeDepthGradient(image: image, target: target.pixels, pixels: target.camera.width * target.camera.height, weight: options.depth)
            _ = try rasterizer.encodeBackward(passes[batch.count], image: image, imageGradient: gradient, slots: slots, statistics: false)
        }
        var penalties = schedule.penalties(i)
        if schedule.fades(i) { penalties.fade = options.fade }
        try optimizer.encodeStep(state, passes: passes, rasterizer: rasterizer, step: i, rates: schedule.rates(i, radius: radius),
                                 penalties: penalties, collectsStatistics: collects)
        if let averages { try optimizer.encodeAverages(state.model, into: averages, decay: schedule.averagingDecay) }
        try gpu.commit(wait: false)

        if let event = schedule.event(i) {
            try gpu.commit(wait: true)
            switch event {
            case .structure:
                try Densifier.restructure(state, step: i, radius: radius, removing: 0.25, atMost: goal ?? most)
                restructured = splatCount
            case .longAxisSplit:
                // By the same factor each time, for early on it is not yet known where many splats are needed.
                let left = schedule.splitsLeft(i), growth = goal.map { pow(max(Double($0) / Double(max(splatCount, 1)), 1), 1 / Double(left)) }
                try Densifier.splitLongAxes(state, step: i, atLeast: growth.map { $0 > 1 ? Int(Double(splatCount) * $0) : 0 } ?? 0, atMost: goal ?? most)
                if left == 5, options.splats == nil, options.density != 0.5 { goal = goalForDensity() }
            case .opacityDecay: Densifier.decayOpacity(state, step: i)
            case .prune: try Densifier.prune(state)
            }
        }
        if i == schedule.averagingStart {
            averages = try gpu.buffer("averages", length: state.model.count * 16)
            try optimizer.encodeAverages(state.model, into: averages!, decay: 0)
        }
    }

    /// How many splats `density` stands for. By now they have split twice since they were last restructured, and how much that added
    /// tells how many the photos ask for in the end: within 7% on Truck, Stump and Bonsai.
    private func goalForDensity() -> Int {
        let usual = 1.2 * Double(splatCount) * Double(splatCount) / Double(max(restructured, 1))
        // Training takes about 2 KB per splat, and for a moment some more.
        let others = Double(gpu.device.currentAllocatedSize) - 2000 * Double(splatCount)
        let room = (0.8 * Double(gpu.device.recommendedMaxWorkingSetSize) - others) / 2200
        return min(Int(min(usual * TrainingOptions.splatShare(density: options.density), max(room, usual))), most)
    }

    /// Uses the averaged scales and opacities, which are less noisy than the last ones.
    private func applyAverages() {
        guard let values = averages?.contents().assumingMemoryBound(to: SIMD4<Float>.self) else { return }
        for i in 0..<state.model.count {
            for k in 0..<3 { state.splats[i * Splat.floatCount + 3 + k] = values[i][k] }
            state.splats[i * Splat.floatCount + 10] = values[i].w
        }
        averages = nil
    }

    /// Draws photos without repeats until all have been used, then starts over.
    private func nextBatch(_ size: Int) -> [Int] {
        var batch: [Int] = [], skipped: [Int] = []
        while batch.count < min(size, targets.count) {
            if stack.isEmpty { stack = Array(targets.indices).shuffled(using: &random) }
            let next = stack.removeLast()
            if batch.contains(next) { skipped.append(next) } else { batch.append(next) }
        }
        stack += skipped
        return batch
    }

    /// Draws what `camera` sees into a texture of its size, which holds display values.
    public func draw(_ camera: Camera, to texture: MTLTexture) throws {
        precondition(camera.width == texture.width && camera.height == texture.height)
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: schedule.maxDegree, settings: options.renderSettings)
        let shown = try cameras.map { try $0.encodeDevelop(image, $0.look, width: camera.width, height: camera.height) } ?? image
        try gpu.run("present") { try processor.present(shown, to: texture, $0) }
        try gpu.commit(wait: true)
    }

    /// How close the splat comes to the photos it learned from, in dB (PSNR), as the mean over at most `limit` of them. `check`
    /// may throw to stop. Photos it never saw would score lower.
    public func photoMatch(limit: Int = 40, check: () throws -> Void = {}) throws -> Double {
        let count = min(limit, targets.count)
        return try (0..<count).reduce(0) { sum, i in
            try check()
            let target = targets[i * targets.count / count][0]
            return try sum + autoreleasepool { try psnr(target.pixels, target.camera, cameras?.settings(photo: target.photo, lens: target.lens), target.part) }
        } / Double(count)
    }

    /// The same for photos that were kept out of training. Nil without any.
    public func photoMatch(_ held: [HeldPhoto], check: () throws -> Void = {}) throws -> Double? {
        guard !held.isEmpty else { return nil }
        try learnControllers()
        return try held.reduce(0) { sum, photo in
            try check()
            return try sum + autoreleasepool { try psnr(photo.image.pixels, photo.camera, lensSettings(photo.camera, lens: photo.lens, exposure: photo.exposure), photo.part) }
        } / Double(held.count)
    }

    /// The same as `ImageQuality.psnr` for what `camera` sees, but quicker.
    func psnr(_ photo: MTLBuffer, _ camera: Camera, _ settings: PPISP.Settings? = nil, _ part: PPISP.Part = .init()) throws -> Double {
        return try psnr(photo, render(camera, settings, part), camera)
    }

    func psnr(_ photo: MTLBuffer, _ image: MTLBuffer, _ camera: Camera) throws -> Double {
        let width = camera.width
        nonisolated(unsafe) let seen = image.contents().assumingMemoryBound(to: SIMD4<Float>.self), truth = photo.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let rows = try concurrentMap(camera.height) { y -> (squares: Double, count: Int) in
            var sum = SIMD4<Float>.zero, count = 0
            for i in y * width..<(y + 1) * width where truth[i].w != 0 {
                count += 1
                let d = (simd_clamp(seen[i], .zero, .one) * 255).rounded(.toNearestOrEven) - SIMD4<Float>(truth[i])
                sum += d * d
            }
            return (Double(sum.x + sum.y + sum.z), count)
        }
        let squares = rows.reduce(0) { $0 + $1.squares } / Double(3 * max(rows.reduce(0) { $0 + $1.count }, 1))
        return 10 * log10(255 * 255 / max(squares, 1e-3))
    }

    private func render(_ camera: Camera, _ settings: PPISP.Settings?, _ part: PPISP.Part = .init()) throws -> MTLBuffer {
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: schedule.maxDegree, settings: options.renderSettings)
        guard let cameras, let settings else { return image }
        let output = try cameras.encodeDevelop(image, settings, width: camera.width, height: camera.height, part: part)
        try gpu.commit(wait: true)
        return output
    }

    /// Teaches a controller for each lens that took enough photos, so that `render` can tell what the lens would have made of a new view.
    /// Exported splats can't use it. Fisheye photos get none, for each of their parts shows another part of the lens.
    public func learnControllers(steps: Int = 1000) throws {
        guard let cameras else { return }
        for (lens, targets) in Dictionary(grouping: targets.map { $0[2] }, by: \.lens) where targets.count >= 10 && !fisheyeLenses.contains(lens) {
            let examples = try targets.map { target in
                try autoreleasepool {
                    let photo = target.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self), (w, h) = (target.camera.width, target.camera.height)
                    return PPISPController.Example(image: try squeezed(target.camera), photo: PPISPController.squeeze(width: w, height: h) { i in
                        SIMD3(Float(photo[i].x), Float(photo[i].y), Float(photo[i].z)) / 255
                    }, exposure: target.exposure)
                }
            }
            let camera = targets[0].camera, values = Array(cameras.lens(lens))
            controllers[lens] = try PPISPController(device: gpu.device, examples: examples, falloff: PPISP.falloff(values, width: camera.width, height: camera.height, side: PPISPController.side),
                                                    curve: (0..<3).flatMap { PPISP.curve(values, $0).map { Float($0) } }, steps: steps, seed: options.seed)
        }
    }

    /// Which of the scene's lenses took this photo, for `render`. Nil if none did.
    public func lens(of photo: URL) throws -> Int? { lensNumbers[try PhotoInfo(photo).lens] }

    private func squeezed(_ camera: Camera) throws -> [Float] {
        let pixels = try render(camera, nil).contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return PPISPController.squeeze(width: camera.width, height: camera.height) { simd_max(SIMD3(pixels[$0].x, pixels[$0].y, pixels[$0].z), .zero) }
    }

    /// What was seen from where `photo` was taken, as its lens would show it.
    public func render(_ photo: HeldPhoto) throws -> Photo { try render(photo.camera, lens: photo.lens, exposure: photo.exposure, part: photo.part) }

    /// What `camera` sees. With `lens`, as a photo taken with that lens would show it, and `exposure` in stops if it is known.
    public func render(_ camera: Camera, lens: Int? = nil, exposure: Float = 0) throws -> Photo { try render(camera, lens: lens, exposure: exposure, part: .init()) }

    /// What `lens` would make of the light from what `camera` sees, or what the splats are shown with if there is no such lens.
    private func lensSettings(_ camera: Camera, lens: Int?, exposure: Float) throws -> PPISP.Settings? {
        guard let cameras, let lens, lens < cameras.lenses else { return cameras?.look }
        let small = camera.resized(width: max(camera.width / 4, 1), height: max(camera.height / 4, 1))
        let photo = try controllers[lens]?.predict(squeezed(small), exposure: exposure) ?? PPISP.plainPhoto
        return .init(photo: photo[...], lens: cameras.lens(lens))
    }

    private func render(_ camera: Camera, lens: Int?, exposure: Float, part: PPISP.Part) throws -> Photo {
        let image = try render(camera, lensSettings(camera, lens: lens, exposure: exposure), part)
        let pixels = image.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        var bytes = [UInt8](repeating: 255, count: camera.width * camera.height * 4)
        for i in 0..<camera.width * camera.height {
            let color = simd_clamp(pixels[i], SIMD4(repeating: 0), SIMD4(repeating: 1)) * 255
            for c in 0..<3 { bytes[i * 4 + c] = UInt8(color[c].rounded(.toNearestOrEven)) }
        }
        return Photo(width: camera.width, height: camera.height, rgba: bytes)
    }
}

/// SplitMix64, so that a seed always gives the same run.
struct SeededRandom: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ z >> 30) &* 0xbf58476d1ce4e5b9
        z = (z ^ z >> 27) &* 0x94d049bb133111eb
        return z ^ z >> 31
    }
}

func concurrentMap<T: Sendable>(_ count: Int, _ body: @Sendable (Int) throws -> T) throws -> [T] {
    var results = [Result<T, any Error>?](repeating: nil, count: count)
    results.withUnsafeMutableBufferPointer { buffer in
        nonisolated(unsafe) let output = buffer
        DispatchQueue.concurrentPerform(iterations: count) { i in output[i] = Result { try body(i) } }
    }
    return try results.map { try $0!.get() }
}
