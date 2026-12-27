import Foundation
import Metal
import Testing
@testable import GossamerCore

@Suite struct OptimizerTests {
    let gpu = try! GPU(device: MTLCreateSystemDefaultDevice()!)

    static let cameras: [Camera] = [0, 0.15].map { angle in
        let (c, s) = (Float(cos(angle)), Float(sin(angle)))
        return Camera(rotation: ([c, 0, s], [0, 1, 0], [-s, 0, c]), translation: [0.1, -0.05, 0.3],
                      focal: [45, 48], center: [21.5, 17.5], width: 43, height: 35)
    }

    /// Runs the training step for a batch of 2 views, and the same update in plain Swift from separately checked gradients.
    @Test func stepsMatchAdamOnTheSummedGradient() throws {
        let rasterizer = try Rasterizer(gpu: gpu), loss = try Loss(gpu: gpu), optimizer = try Optimizer(gpu: gpu)
        var splats = RasterizerTests.scene(count: 40), rest = RasterizerTests.rest(count: 40)
        splats[3].position = [0, 0, -50] // Behind both cameras, so it must stay as it is.
        var settings = RenderSettings()
        settings.minAlpha = 1e-7
        settings.stopTransmittance = 0
        let targets = try Self.cameras.map { camera in
            let image = try rasterizer.render(RasterizerTests.scene(count: 40, seed: 77), camera: camera, settings: settings)
            var bytes = [UInt8](repeating: 255, count: image.count * 4)
            for i in image.indices { for c in 0..<3 { bytes[i * 4 + c] = UInt8(min(max(image[i][c], 0), 1) * 255) } }
            return Photo(width: 43, height: 35, rgba: bytes)
        }
        let weights = LossWeights(l1: 0.35, l2: 6, dssim: 0.65)
        let state = try TrainingState(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, step: 0)
        let n = splats.count, width = Splat.floatCount + 45
        var parameters = RasterizerTests.doubles(splats, rest: rest)
        let start = parameters
        var m = [Double](repeating: 0, count: n * width), v = m

        for step in 1...3 {
            // Gradients for the current parameters, one view at a time.
            var gradient = [Double](repeating: 0, count: n * width)
            let current = (0..<n).map { i in parameters[i * width..<(i + 1) * width].map { Float($0) } }
            splats = current.map { Splat(floats: Array($0.prefix(14))) }
            rest = current.flatMap { $0.dropFirst(14) }
            for (camera, target) in zip(Self.cameras, targets) {
                let one = try rasterizer.gradients(splats, rest: rest, camera: camera, settings: settings) { image in
                    try! loss.encodeGradient(image: gpu.upload(image, as: "a"), target: gpu.upload(target.rgba, as: "b"),
                                             width: 43, height: 35, weights: weights).array(of: SIMD4<Float>.self, count: 43 * 35)
                }
                for (k, value) in withoutMotion(one).enumerated() { gradient[k] += Double(value) }
            }

            var passes = try Self.cameras.enumerated().map {
                try rasterizer.encodeProjection(state.model, camera: $1, degree: 3, settings: settings, slot: $0, slots: 2)
            }
            for i in passes.indices {
                let image = try rasterizer.encodeRender(&passes[i])
                let pixels = try loss.encodeGradient(image: image, target: gpu.upload(targets[i].rgba, as: "target"),
                                                     width: 43, height: 35, weights: weights)
                _ = try rasterizer.encodeBackward(passes[i], image: image, imageGradient: pixels, slots: 2, statistics: true)
            }
            let rates = LearningRates(position: 1e-3, scale: 0.04, rotation: 0.004, opacity: 0.05, dc: 0.0025, rest: 6.5e-4)
            let penalties = Penalties(scale: 1e-3, entropy: 0.03, fade: 0.99)
            try optimizer.encodeStep(state, passes: passes, rasterizer: rasterizer, step: step, rates: rates, penalties: penalties,
                                     collectsStatistics: true)

            let (b1, b2) = (0.6, 0.9985)
            for i in 0..<n where i != 3 {
                let old = Array(parameters[i * width..<(i + 1) * width])
                func apply(_ k: Int, _ rate: Float, square: Double, penalty: Double = 0) {
                    let at = i * width + k
                    m[at] = b1 * m[at] + (1 - b1) * gradient[at]
                    v[at] = b2 * v[at] + (1 - b2) * square
                    let denominator = (v[at] / (1 - pow(b2, Double(step)))).squareRoot() + 1e-8
                    parameters[at] -= Double(rate) * (m[at] / (1 - pow(b1, Double(step))) / denominator + min(max(penalty / denominator, -10), 10))
                }
                func square(_ k: Int) -> Double { gradient[i * width + k] * gradient[i * width + k] }
                for k in 0..<3 { apply(k, rates.position, square: square(k)) }
                for k in 3..<6 { apply(k, rates.scale, square: square(k), penalty: 1e-3 * exp(old[k])) }
                for k in 6..<10 { apply(k, rates.rotation, square: square(k)) }
                let p = 1 / (1 + exp(-old[10]))
                // Each view contributes weight / (visible splats in that view). All but splat 3 are visible in both.
                apply(10, rates.opacity, square: square(10), penalty: 0.03 * 2 / Double(n - 1) * p * (1 - p) * -old[10])
                let faded = 0.99 * 0.99 / (1 + exp(-parameters[i * width + 10])) // Two views see it
                parameters[i * width + 10] = log(faded / (1 - faded))
                for k in 11..<width { // One second moment per color
                    let first = 11 + (k - 11) / 3 * 3
                    apply(k, k < 14 ? rates.dc : rates.rest, square: (square(first) + square(first + 1) + square(first + 2)) / 3)
                }
            }
        }

        let geometry = state.model.geometry.array(of: Float.self, count: n * 14), actualRest = state.model.rest.array(of: Float.self, count: n * 45)
        for (name, range) in ["position": 0..<3, "scale": 3..<6, "rotation": 6..<10, "opacity": 10..<11, "color": 11..<59] {
            var worst = 0.0, largest = 0.0
            for i in 0..<n {
                for k in range {
                    let actual = Double(k < 14 ? geometry[i * 14 + k] : actualRest[i * 45 + k - 14])
                    worst = max(worst, abs(actual - parameters[i * width + k]))
                    largest = max(largest, abs(parameters[i * width + k] - start[i * width + k]))
                }
            }
            #expect(largest > 1e-4)
            #expect(worst / largest < 0.02, "\(name): worst error \(worst), largest change \(largest)")
        }

        let stats = state.statistics.array(of: DensityStatistics.self, count: n)
        #expect(stats[3].views == 0 && stats[3].everVisible == 0)
        #expect(stats[0].views == 6 && stats[0].everVisible == 1)
        #expect(stats.allSatisfy { $0.gradientSum <= $0.absoluteGradientSum * 1.0001 })
        #expect(stats[0].gradientSum > 0)
    }
}
