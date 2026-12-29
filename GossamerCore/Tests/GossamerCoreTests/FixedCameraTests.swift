import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct FixedCameraTests
{
    /// Noise as three microphones hear it: at different times, volumes and with an echo.
    @Test func soundLinesUpMovies() throws
    {
        var random = SeededRandom(state: 1)
        let source = (0..<60000).map { _ in Float.random(in: -1...1, using: &random) }
        let late = [500, 0, 1234]
        let heard = late.enumerated().map { i, start -> [Float] in
            (0..<40000).map { k -> Float in
                let direct = source[start + k] * Float(i + 1)
                let echo = 0.4 * source[start + k + 300 - 150 * i]
                return direct + echo + Float.random(in: -0.5...0.5, using: &random)
            }
        }
        // One that starts later hears the same thing earlier in its recording.
        let starts = try #require(SoundAligner.align(heard, rate: 8000))
        for (found, start) in zip(starts, late)
        {
            #expect(abs(found - Double(1234 - start) / 8000) < 1e-3)
        }
        let others = (0..<40000).map { _ in Float.random(in: -1...1, using: &random) }
        #expect(SoundAligner.align([heard[0], others], rate: 8000) == nil)
    }

    @Test func emptyRoomIsTheMiddleOfAllFrames() throws
    {
        var random = SeededRandom(state: 3)
        let device = MTLCreateSystemDefaultDevice()!
        let length = 1000
        let frames = (0..<7).map { _ in (0..<length).map { _ in UInt8.random(in: 0...255, using: &random) } }
        let buffers = frames.map { device.makeBuffer(bytes: $0, length: length)! }
        let result = try MovingGPU(gpu: GPU(device: device)).room(buffers, people: buffers.map { _ in nil }).pixels
        #expect(result.array(of: UInt8.self, count: length) == (0..<length).map { i in frames.map { $0[i] }.sorted()[3] })
    }

    /// Four cameras around a floor and people, whose details have descriptors of their own.
    @Test func findsCamerasLensAndFocalLength() throws
    {
        var random = SeededRandom(state: 2)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &random)
        }
        let bend = Distortion(k1: 0.03, k2: -0.02)
        func camera(_ degrees: Float, _ focal: Float) -> Camera
        {
            let a = degrees * .pi / 180
            let from = SIMD3<Float>(4 * sin(a), -1.8, -4 * cos(a))
            let z = simd_normalize(SIMD3(0, -0.8, 0) - from)
            let x = simd_normalize(simd_cross([0, 1, 0], z))
            let y = simd_cross(z, x)
            return Camera(
                rotation: (x, y, z), translation: -SIMD3(simd_dot(x, from), simd_dot(y, from), simd_dot(z, from)), focal: [focal, focal],
                center: [800, 450], width: 1600, height: 900)
        }
        let angles: [Float] = [-70, -25, 20, 65]
        let truth = angles.map { camera($0, 1090) }
        let guess = angles.map { d -> Camera in
            var c = camera(d + r(-1...1), 1060)
            c.translation += SIMD3(r(-0.05...0.05), r(-0.05...0.05), r(-0.05...0.05))
            return c
        }
        let moments = (0..<5).map { t -> [Features] in
            let points = (0..<(t == 0 ? 400 : 60)).map { _ in
                t == 0 ? SIMD3(r(-2...2), 0, r(-2...2)) : SIMD3(r(-0.8...0.8), r(-1.8...0), r(-0.8...0.8))
            }
            var all = [Features](repeating: Features(), count: 4)
            for p in points
            {
                let own = (0..<128).map { _ in r(0...1) }
                let length = own.reduce(0) { $0 + $1 * $1 }.squareRoot()
                for (i, c) in truth.enumerated()
                {
                    let q = SIMD3(simd_dot(c.rotation.0, p), simd_dot(c.rotation.1, p), simd_dot(c.rotation.2, p)) + c.translation
                    let at = bend.apply(SIMD2(q.x, q.y) / q.z) * c.focal + c.center
                    guard at.x > 0, at.y > 0, at.x < 1600, at.y < 900, r(0...1) < 0.8 else
                    {
                        continue
                    }
                    all[i].positions.append(at + SIMD2(r(-0.3...0.3), r(-0.3...0.3)))
                    all[i].descriptors += own.map { UInt8(min($0 / length * 512, 255)) }
                }
            }
            return all
        }
        var refiner = try FixedCameraRefiner([guess], features: moments, gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        let found = try refiner.refine()
        let compared = PoseComparison(estimated: found.cameras, reference: truth)
        #expect(compared.rotationErrors.max()! < 0.3 && compared.positionErrors.max()! < 0.01, "\(compared)")
        #expect(abs(compared.focalRatio - 1) < 0.01)
        #expect(abs(found.distortions[0].k1 - bend.k1) < 0.015)
        #expect(PoseComparison(estimated: guess, reference: truth).rotationErrors.max()! > 0.5)
    }
}
