import Dispatch
import Foundation
import Metal
import simd

public struct TrainingOptions: Sendable {
    public var loss = LossWeights(l1: 0, l2: 6, dssim: 1)
    /// See `RenderSettings.coverage`.
    public var coverage: Float = 0.7
    public var seed: UInt64 = 0
    public init() {}

    public var renderSettings: RenderSettings {
        var settings = RenderSettings()
        settings.coverage = coverage
        return settings
    }
}

public struct TrainingProgress: Sendable {
    public var iteration, splatCount: Int
    public var seconds: Double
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
    let state: TrainingState
    private let loss: Loss
    private let optimizer: Optimizer
    private let detail: Detail
    private let schedule = Schedule()
    private let radius: Float
    /// Every photo at 1/1, 1/2 and 1/4 size.
    private let targets: [[Target]]
    private var random: SeededRandom
    private var stack: [Int] = []
    private var averages: MTLBuffer?

    public init(device: MTLDevice, scene: ColmapScene, options: TrainingOptions = TrainingOptions()) throws {
        self.options = options
        gpu = try GPU(device: device)
        rasterizer = try Rasterizer(gpu: gpu)
        loss = try Loss(gpu: gpu)
        optimizer = try Optimizer(gpu: gpu)
        detail = try Detail(gpu: gpu)
        radius = scene.radius
        random = SeededRandom(state: options.seed)
        targets = try Self.loadTargets(scene.train, device: device)
        state = try TrainingState(device: device, geometry: initialSplats(scene.points).flatMap(\.floats), rest: nil, step: 0)
    }

    public var splatCount: Int { state.model.count }

    private static func loadTargets(_ views: [ColmapScene.View], device: MTLDevice) throws -> [[Target]] {
        let results = try concurrentMap(views.count) { i in
            let photo = try Photo(contentsOf: views[i].url)
            return [photo, photo.downscaled(by: 2), photo.downscaled(by: 4)]
        }
        return try results.enumerated().map { i, sizes in
            try sizes.map { photo in
                guard let pixels = device.makeBuffer(bytes: photo.rgba, length: photo.rgba.count, options: .storageModeShared) else {
                    throw KataError.gpu("not enough memory for the photos")
                }
                return Target(camera: views[i].camera.resized(width: photo.width, height: photo.height), pixels: pixels)
            }
        }
    }

    /// Milliseconds of GPU time per stage so far. Only recorded while training with `profile`.
    public var stageMilliseconds: [String: Double] {
        gpu.timings.reduce(into: [:]) { $0[$1.stage, default: 0] += $1.seconds * 1000 }
    }

    /// `profile` runs every stage on its own to time it, which slows training down.
    public func train(profile: Bool = false, progress: (TrainingProgress) -> Void = { _ in }) throws {
        gpu.isDeferred = !profile
        defer { gpu.isDeferred = false }
        let start = Date()
        for i in 1..<schedule.iterations {
            try step(i)
            progress(TrainingProgress(iteration: i, splatCount: splatCount, seconds: Date().timeIntervalSince(start)))
        }
        try gpu.commit(wait: true)
        applyAverages()
    }

    private func step(_ i: Int) throws {
        let level = schedule.downscale(i).trailingZeroBitCount
        let batch = nextBatch(schedule.batch(i)).map { targets[$0][level] }
        let settings = options.renderSettings
        var passes = try batch.enumerated().map { slot, target in
            try rasterizer.encodeProjection(state.model, camera: target.camera, degree: schedule.degree(i), settings: settings,
                                            slot: slot, slots: batch.count)
        }
        try gpu.commit(wait: true)
        let collects = schedule.collectsDensityStatistics(i)
        for (slot, target) in batch.enumerated() {
            let image = try rasterizer.encodeRender(&passes[slot])
            let gradient = try loss.encodeGradient(image: image, target: target.pixels, width: target.camera.width,
                                                   height: target.camera.height, weights: options.loss)
            _ = try rasterizer.encodeBackward(passes[slot], image: image, imageGradient: gradient, slots: batch.count, statistics: collects)
            if schedule.collectsDetailStatistics(i) {
                let map = try detail.encodeMap(target.pixels, width: target.camera.width, height: target.camera.height)
                try detail.encodeStatistics(state, pass: passes[slot], rasterizer: rasterizer, map: map, imageGradient: gradient,
                                            seed: UInt32.random(in: 0...UInt32.max, using: &random))
            }
        }
        try optimizer.encodeStep(state, passes: passes, rasterizer: rasterizer, step: i, rates: schedule.rates(i, radius: radius),
                                 penalties: schedule.penalties(i), collectsStatistics: collects)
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
