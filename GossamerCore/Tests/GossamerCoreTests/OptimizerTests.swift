import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite struct OptimizerTests
{
    let gpu = try! GPU(device: MTLCreateSystemDefaultDevice()!)

    static let cameras: [Camera] = [0, 0.15].map { angle in
        let c = Float(cos(angle))
        let s = Float(sin(angle))
        return Camera(
            rotation: ([c, 0, s], [0, 1, 0], [-s, 0, c]), translation: [0.1, -0.05, 0.3],
            focal: [45, 48], center: [21.5, 17.5], width: 43, height: 35)
    }

    /// Runs the training step for a batch of 2 views, and the same update in plain Swift from separately checked gradients.
    @Test func stepsMatchAdamOnTheSummedGradient() throws
    {
        let rasterizer = try Rasterizer(gpu: gpu)
        let loss = try Loss(gpu: gpu)
        let optimizer = try Optimizer(gpu: gpu)
        var splats = RasterizerTests.scene(count: 40)
        splats[3].position = [0, 0, -50] // Behind both cameras, so it must stay as it is.
        let rest = RasterizerTests.rest(count: 40)
        var settings = RenderSettings()
        settings.minAlpha = 1e-7
        settings.stopTransmittance = 0
        let targets = try Self.cameras.map { try target(rasterizer, $0, settings) }
        let weights = LossWeights(l1: 0.35, l2: 6, dssim: 0.65)
        let state = try TrainingState(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, step: 0)
        let start = RasterizerTests.doubles(splats, rest: rest)
        var reference = AdamReference(parameters: start, splatCount: splats.count, hidden: 3)
        // Harmonics learn 10 times as fast as in training, so that rounding to 16 bits hides no mistakes.
        let rates = LearningRates(position: 1e-3, scale: 0.04, rotation: 0.004, opacity: 0.05, dc: 0.0025, rest: 6.5e-3)
        for step in 1...3
        {
            let gradient = try summedGradient(rasterizer, loss, reference, targets, settings, weights)
            var passes = try Self.cameras.enumerated().map {
                try rasterizer.encodeProjection(state.model, camera: $1, degree: 3, settings: settings, slot: $0, slots: 2)
            }
            for i in passes.indices
            {
                passes[i].collectsStatistics = true
            }
            let images = try rasterizer.encodeRender(&passes)
            let gradients = try images.enumerated().map { i, image in
                try loss.encodeGradient(
                    image: image, target: gpu.upload(targets[i].rgba, as: "target"), width: 43, height: 35, weights: weights, slot: i)
            }
            _ = try rasterizer.encodeBackward(passes, imageGradients: gradients)
            try optimizer.encodeStep(
                state, passes: passes, rasterizer: rasterizer, step: step, rates: rates,
                penalties: Penalties(scale: 1e-3, entropy: 0.03, fade: 0.99),
                collectsStatistics: true)
            reference.step(step, gradient, rates, scalePenalty: 1e-3, entropyPenalty: 0.03, fade: 0.99)
        }
        expectMatch(state, reference.parameters, start: start)

        let stats = state.statistics.array(of: DensityStatistics.self, count: splats.count)
        #expect(stats[3].views == 0 && stats[3].everVisible == 0)
        #expect(stats[0].views == 6 && stats[0].everVisible == 1)
        #expect(stats.allSatisfy { $0.gradientSum <= $0.absoluteGradientSum * 1.0001 })
        #expect(stats[0].gradientSum > 0)
    }

    /// Geometry, harmonics and motion after some steps
    private func trained(degree: Int, motion: [Motion]?, collectsStatistics: Bool, fade: Float = 1, steps: Int = 2) throws -> [[Float]]
    {
        let rasterizer = try Rasterizer(gpu: gpu)
        let loss = try Loss(gpu: gpu)
        let optimizer = try Optimizer(gpu: gpu)
        let count = 40
        let state = try TrainingState(
            device: gpu.device, geometry: RasterizerTests.scene(count: count).flatMap(\.floats), rest: RasterizerTests.rest(count: count),
            motion: motion, step: 0)
        let settings = RenderSettings()
        let target = try target(rasterizer, Self.cameras[0], settings)
        let rates = LearningRates(
            position: 1e-3, scale: 0.04, rotation: 0.004, opacity: 0.05, dc: 0.0025, rest: 6.5e-4, velocity: 0.01, time: 0.01, duration: 0.01)
        for step in 1...steps
        {
            var passes = [
                try rasterizer.encodeProjection(state.model, camera: Self.cameras[0], degree: degree, settings: settings, slot: 0, slots: 1)
            ]
            passes[0].collectsStatistics = collectsStatistics
            let image = try rasterizer.encodeRender(&passes)[0]
            let gradient = try loss.encodeGradient(
                image: image, target: gpu.upload(target.rgba, as: "target"), width: 43, height: 35, weights: LossWeights(l1: 0.35, l2: 6, dssim: 0.65), slot: 0)
            _ = try rasterizer.encodeBackward(passes, imageGradients: [gradient])
            try optimizer.encodeStep(
                state, passes: passes, rasterizer: rasterizer, step: step, rates: rates,
                penalties: Penalties(scale: 0, entropy: 0, fade: fade), collectsStatistics: collectsStatistics)
        }
        try expectRightBoxes(rasterizer, state.model, settings)
        return [
            state.model.geometry.array(of: Float.self, count: count * Splat.floatCount),
            state.model.harmonics(0..<count),
            state.model.motion.array(of: Float.self, count: count * Motion.floatCount)
        ]
    }

    /// The optimizer moves the boxes along with the splats.
    private func expectRightBoxes(_ rasterizer: Rasterizer, _ model: SplatModel, _ settings: RenderSettings) throws
    {
        let floats = (model.count + 31) / 32 * 7
        let kept = try #require(model.boxes).array(of: Float.self, count: floats)
        model.boxes = nil
        _ = try rasterizer.render(model, camera: Self.cameras[0], degree: 0, settings: settings)
        #expect(try kept == #require(model.boxes).array(of: Float.self, count: floats))
    }

    /// Each kind of step has its own shader. Splats that could move but don't must learn the same as those that can't.
    @Test(arguments: 0...3) func kindsOfStepsAgree(degree: Int) throws
    {
        let start = RasterizerTests.rest(count: 40).map { Float(Float16($0)) }
        let still = try trained(degree: degree, motion: nil, collectsStatistics: true)
        for other in [
            try trained(degree: degree, motion: [Motion](repeating: .still, count: 40), collectsStatistics: true),
            try trained(degree: degree, motion: nil, collectsStatistics: false)
        ]
        {
            for (one, two) in zip(still, other)
            {
                #expect(zip(one, two).allSatisfy { abs($0 - $1) <= 1e-5 * max(abs($0), 1) })
            }
        }
        // Only harmonics up to the degree learn.
        let learned = Set(start.indices.filter { still[1][$0] != start[$0] }.map { $0 % SplatModel.restCount / 3 })
        #expect(learned == Set(0..<degree * (degree + 2)))
    }

    @Test func movingSplatsLearnTheirWay() throws
    {
        let motion = Motion(velocity: [0.1, 0, 0], time: 0, logDuration: 0)
        let moved = try trained(degree: 1, motion: [Motion](repeating: motion, count: 40), collectsStatistics: true)[2]
        #expect((0..<40).contains { moved[$0 * Motion.floatCount] != 0.1 })
        #expect((0..<40).contains { moved[$0 * Motion.floatCount + 4] != 0 })
    }

    /// Whoever moves stays solid.
    @Test func onlyStillSplatsFade() throws
    {
        let moving = Motion(velocity: [0.1, 0, 0], time: 0, logDuration: 0)
        let motion = (0..<40).map { $0 % 2 == 0 ? Motion.still : moving }
        let plain = try opacities(motion, fade: 1)
        let faded = try opacities(motion, fade: 0.9)
        for i in motion.indices
        {
            // The GPU adds up gradients in any order, so even the same step twice may round differently.
            #expect(motion[i].isStill ? faded[i] < plain[i] - 0.1 : abs(faded[i] - plain[i]) <= 1e-5)
        }
    }

    /// Opacity logits after one step
    private func opacities(_ motion: [Motion], fade: Float) throws -> [Float]
    {
        let geometry = try trained(degree: 0, motion: motion, collectsStatistics: true, fade: fade, steps: 1)[0]
        return motion.indices.map { geometry[$0 * Splat.floatCount + 10] }
    }

    private func target(_ rasterizer: Rasterizer, _ camera: Camera, _ settings: RenderSettings) throws -> Photo
    {
        let image = try rasterizer.render(RasterizerTests.scene(count: 40, seed: 77), camera: camera, settings: settings)
        let bytes = image.flatMap { pixel in (0..<3).map { UInt8(min(max(pixel[$0], 0), 1) * 255) } + [255] }
        return Photo(width: 43, height: 35, rgba: bytes)
    }

    /// For the reference's parameters, one view at a time
    private func summedGradient(
        _ rasterizer: Rasterizer, _ loss: Loss, _ reference: AdamReference, _ targets: [Photo], _ settings: RenderSettings,
        _ weights: LossWeights
    ) throws -> [Double]
    {
        let (splats, rest) = reference.model
        var sum = [Double](repeating: 0, count: reference.parameters.count)
        for (camera, target) in zip(Self.cameras, targets)
        {
            let one = try rasterizer.gradients(splats, rest: rest, camera: camera, settings: settings) { image in
                try! loss.encodeGradient(
                    image: gpu.upload(image, as: "a"), target: gpu.upload(target.rgba, as: "b"), width: 43, height: 35, weights: weights
                ).array(of: SIMD4<Float>.self, count: 43 * 35)
            }
            for (k, value) in withoutMotion(one).enumerated()
            {
                sum[k] += Double(value)
            }
        }
        return sum
    }

    private func expectMatch(_ state: TrainingState, _ parameters: [Double], start: [Double])
    {
        let count = state.model.count
        let width = AdamReference.width
        let geometry = state.model.geometry.array(of: Float.self, count: count * 14)
        let rest = state.model.harmonics(0..<count)
        for (name, range) in ["position": 0..<3, "scale": 3..<6, "rotation": 6..<10, "opacity": 10..<11, "color": 11..<14, "harmonics": 14..<59]
        {
            var worst = 0.0
            var largest = 0.0
            for at in (0..<count).flatMap({ i in range.map { i * width + $0 } })
            {
                let (i, k) = at.quotientAndRemainder(dividingBy: width)
                let actual = Double(k < 14 ? geometry[i * 14 + k] : rest[i * 45 + k - 14])
                worst = max(worst, abs(actual - parameters[at]))
                largest = max(largest, abs(parameters[at] - start[at]))
            }
            #expect(largest > 1e-4)
            #expect(worst / largest < 0.02, "\(name): worst error \(worst), largest change \(largest)")
        }
    }
}
