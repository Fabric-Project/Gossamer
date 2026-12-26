import Dispatch
import Foundation
import Metal
import simd

public struct TrainingOptions: Sendable {
    public var loss = LossWeights(l1: 0, l2: 6, dssim: 1)
    /// See `RenderSettings.coverage`.
    public var coverage: Float = 0.7
    public var seed: UInt64 = 0
    /// Trains this many times as long as InstantGS.
    public var stretch = 1
    /// Multiplies a splat's opacity each time a view sees it, so that only splats the photos keep asking for stay. Helps where cameras
    /// are few; 4C4D uses about 0.997.
    public var fade: Float = 1
    /// How much it counts if splats are nearer or farther than depth maps say, where there are any
    public var depth: Float = 0
    public init() {}

    public var renderSettings: RenderSettings {
        var settings = RenderSettings()
        settings.coverage = coverage
        return settings
    }
}

public struct TrainingProgress: Sendable {
    public var iteration, iterations, splatCount: Int
    public var seconds: Double
}

/// A photo to learn from, with the camera that took it. Both have the same size, and the photo no lens distortion.
struct TrainingPhoto: Sendable {
    var image: PixelImage
    var camera: Camera
}

/// Fits splats to posed photos with the InstantGS schedule.
public final class Trainer {
    private struct Target {
        var camera: Camera
        var pixels: MTLBuffer
    }

    public let options: TrainingOptions
    let gpu: GPU
    let rasterizer: Rasterizer
    private let processor: ImageProcessor
    let state: TrainingState
    private let loss: Loss
    private let optimizer: Optimizer
    private let detail: Detail
    private let schedule: Schedule
    private let radius: Float
    /// Every photo at 1/1, 1/2 and 1/4 size.
    private let targets: [[Target]]
    /// Nearness that some cameras should see, see `Loss.encodeDepthGradient`, and what it is multiplied by
    private let depths: [(target: Target, nearness: Float)]
    private var random: SeededRandom
    private var stack: [Int] = []
    private var averages: MTLBuffer?

    /// Learns from the scene's training photos at full size.
    public convenience init(device: MTLDevice, scene: ColmapScene, options: TrainingOptions = TrainingOptions()) throws {
        let gpu = try GPU(device: device), photos = try PhotoSet(scene.train.map { try PhotoInfo($0.url) }, processor: ImageProcessor(gpu: gpu), room: 0)
        var loaded: [TrainingPhoto] = []
        try photos.resized(Array(scene.train.indices), longestSide: nil) { loaded += $0.map { TrainingPhoto(image: $0.image, camera: scene.train[$0.photo].camera) } }
        try self.init(gpu: gpu, photos: loaded, points: scene.points, options: options)
    }

    convenience init(gpu: GPU, photos: [TrainingPhoto], points: [ColmapScene.Point], options: TrainingOptions) throws {
        try self.init(gpu: gpu, photos: photos, splats: initialSplats(points), motion: nil, options: options)
    }

    init(gpu: GPU, photos: [TrainingPhoto], splats: [Splat], motion: [Motion]?, depths maps: [DepthMap] = [], options: TrainingOptions) throws {
        self.options = options
        schedule = Schedule(stretch: options.stretch)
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
            levels.map { Target(camera: photos[i].camera.resized(width: $0[i].width, height: $0[i].height), pixels: $0[i].pixels) }
        }
        depths = try options.depth > 0 ? maps.compactMap { map in
            guard let (values, nearness) = map.target() else { return nil }
            guard let buffer = gpu.device.makeBuffer(bytes: values, length: values.count * 4) else { throw GossamerError.gpu("no memory for depth") }
            return (Target(camera: map.camera, pixels: buffer), nearness)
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
            try progress(TrainingProgress(iteration: i, iterations: schedule.iterations, splatCount: splatCount, seconds: Date().timeIntervalSince(start)))
        }
        try gpu.commit(wait: true)
        applyAverages()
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
        let collects = schedule.collectsDensityStatistics(i)
        for (slot, target) in batch.enumerated() {
            let image = try rasterizer.encodeRender(&passes[slot])
            let gradient = try loss.encodeGradient(image: image, target: target.pixels, width: target.camera.width,
                                                   height: target.camera.height, weights: options.loss)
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
        if i > 50 * options.stretch { penalties.fade = options.fade }
        try optimizer.encodeStep(state, passes: passes, rasterizer: rasterizer, step: i, rates: schedule.rates(i, radius: radius),
                                 penalties: penalties, collectsStatistics: collects)
        if let averages { try optimizer.encodeAverages(state.model, into: averages, decay: schedule.averagingDecay) }
        try gpu.commit(wait: false)

        if let event = schedule.event(i) {
            try gpu.commit(wait: true)
            switch event {
            case .structure: try Densifier.restructure(state, step: i, radius: radius, removing: 0.25)
            case .longAxisSplit: try Densifier.splitLongAxes(state, step: i)
            case .opacityDecay: Densifier.decayOpacity(state, step: i)
            case .prune: try Densifier.prune(state)
            }
        }
        if i == schedule.averagingStart {
            averages = try gpu.buffer("averages", length: state.model.count * 16)
            try optimizer.encodeAverages(state.model, into: averages!, decay: 0)
        }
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
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: 3, settings: options.renderSettings)
        try gpu.run("present") { try processor.present(image, to: texture, $0) }
        try gpu.commit(wait: true)
    }

    /// How close the splat comes to the photos it learned from, in dB (PSNR), as the mean over at most `limit` of them. `check`
    /// may throw to stop. Photos it never saw would score lower.
    public func photoMatch(limit: Int = 40, check: () throws -> Void = {}) throws -> Double {
        let count = min(limit, targets.count)
        return try (0..<count).reduce(0) { sum, i in
            try check()
            let target = targets[i * targets.count / count][0]
            return try sum + autoreleasepool { try psnr(target.pixels, target.camera) }
        } / Double(count)
    }

    /// The same as `ImageQuality.psnr` for what `camera` sees, but quicker.
    func psnr(_ photo: MTLBuffer, _ camera: Camera) throws -> Double {
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: 3, settings: options.renderSettings), width = camera.width
        nonisolated(unsafe) let seen = image.contents().assumingMemoryBound(to: SIMD4<Float>.self), truth = photo.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let squares = try concurrentMap(camera.height) { y -> Double in
            var sum = SIMD4<Float>.zero
            for i in y * width..<(y + 1) * width {
                let d = (simd_clamp(seen[i], .zero, .one) * 255).rounded(.toNearestOrEven) - SIMD4<Float>(truth[i])
                sum += d * d
            }
            return Double(sum.x + sum.y + sum.z)
        }.reduce(0, +) / Double(3 * width * camera.height)
        return 10 * log10(255 * 255 / max(squares, 1e-3))
    }

    public func render(_ camera: Camera) throws -> Photo {
        let (_, image) = try rasterizer.render(state.model, camera: camera, degree: 3, settings: options.renderSettings)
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
