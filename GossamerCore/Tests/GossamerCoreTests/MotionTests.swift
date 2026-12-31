import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct MotionTests
{
    let rasterizer = try! Rasterizer(device: MTLCreateSystemDefaultDevice()!)
    static let camera: Camera = {
        var camera = Camera(translation: [0, 0, 0.5], focal: [90, 96], center: [43, 35], width: 86, height: 70)
        camera.time = 0.4
        return camera
    }()
    static let settings: RenderSettings = {
        var settings = RenderSettings()
        settings.minAlpha = 1e-7
        settings.stopTransmittance = 0
        return settings
    }()

    /// Splats several pixels wide, because InstantGS's opacity gradient ignores the pixel filter.
    static func scene() -> ([Splat], [Motion])
    {
        var random = SeededRandom(state: 5)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &random)
        }
        let splats = (0..<12).map { _ in
            Splat(
                position: [r(-0.6...0.6), r(-0.5...0.5), r(1.5...2.5)], logScale: [r(-1.9...(-1.4)), r(-1.9...(-1.4)), r(-1.9...(-1.4))],
                rotation: [1, r(-0.5...0.5), r(-0.5...0.5), r(-0.5...0.5)], opacityLogit: r(-1...1), dc: [r(-1...1), r(-1...1), r(-1...1)])
        }
        return (
            splats,
            splats.map { _ in Motion(velocity: [r(-1...1), r(-1...1), r(-1...1)], time: r(0.1...0.7), logDuration: r(-1.6...(-0.7))) }
        )
    }

    @Test func movedSplatsLookLikeSplatsPlacedThere() throws
    {
        let (splats, motion) = Self.scene()
        let placed = zip(splats, motion).map { splat, path in
            var copy = splat
            let dt = Self.camera.time - path.time
            let o = exp(-0.5 * pow(dt / exp(path.logDuration), 2)) / (1 + exp(-splat.opacityLogit))
            copy.position += dt * path.velocity
            copy.opacityLogit = log(o / (1 - o))
            return copy
        }
        let a = try rasterizer.render(splats, motion: motion, camera: Self.camera, settings: Self.settings)
        let b = try rasterizer.render(placed, camera: Self.camera, settings: Self.settings)
        #expect(zip(a, b).allSatisfy { simd_reduce_max(simd_abs($0 - $1)) < 1e-4 })
    }

    @Test func motionGradientsMatchFiniteDifferences() throws
    {
        let (splats, motion) = Self.scene()
        // Smooth across the image, so that moving a splat changes the loss.
        func weight(_ i: Int) -> SIMD4<Float>
        {
            SIMD4(Float(i % 86) / 43 - 1, Float(i / 86) / 35 - 1, 0.5, 0)
        }
        func loss(_ motion: [Motion]) throws -> Double
        {
            try rasterizer.render(splats, motion: motion, camera: Self.camera, settings: Self.settings).enumerated()
                .reduce(0) { $0 + Double(simd_dot($1.element, weight($1.offset))) }
        }
        let gradient = try rasterizer.gradients(splats, motion: motion, camera: Self.camera, settings: Self.settings) {
            $0.indices.map(weight)
        }
        for k in 0..<Motion.floatCount
        {
            var worst = 0.0
            var largest = 0.0
            for i in splats.indices
            {
                func moved(_ d: Float) -> [Motion]
                {
                    var copy = motion
                    var f = motion[i].floats
                    f[k] += d
                    copy[i] = f.withUnsafeBufferPointer { Motion(at: $0.baseAddress!) }
                    return copy
                }
                let step: Float = 2e-2 // Large enough to stand out from the rounding of 16-bit colors
                let expected = (try loss(moved(step)) - loss(moved(-step))) / Double(2 * step)
                worst = max(worst, abs(expected - Double(gradient[i * 64 + 59 + k])))
                largest = max(largest, abs(expected))
            }
            #expect(largest > 1 && worst / largest < 0.03, "motion value \(k): worst error \(worst), largest gradient \(largest)")
        }
    }
}
