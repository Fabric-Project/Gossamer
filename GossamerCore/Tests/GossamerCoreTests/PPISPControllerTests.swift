import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct PPISPControllerTests
{
    /// Scenes that a camera made brighter the darker they are. The controller must learn to do the same for one it has not seen.
    @Test func learnsAutomaticExposure() throws
    {
        var random = SeededRandom(state: 3)
        let count = PPISPController.side * PPISPController.side
        let curve: [Float] = [1, 1, 1, 0.5, 1, 1, 1, 0.5, 1, 1, 1, 0.5]
        func scene(_ level: Float) -> (image: [Float], stops: Float)
        {
            ((0..<count * 3).map { _ in level * .random(in: 0.8...1.2, using: &random) }, log2(0.4 / level) / 2)
        }
        let examples = (0..<40).map { i -> PPISPController.Example in
            let s = scene(0.2 + 0.4 * Float(i) / 39)
            return .init(image: s.image, photo: s.image.map { min($0 * exp2(s.stops), 1) }, exposure: 0)
        }
        let controller = try PPISPController(
            device: MTLCreateSystemDefaultDevice()!, examples: examples, falloff: [Float](repeating: 1, count: count * 3), curve: curve,
            steps: 200, seed: 0)
        for level in [Float(0.25), 0.35, 0.5]
        {
            let s = scene(level)
            let found = try controller.predict(s.image, exposure: 0)
            #expect(abs(Float(found[0]) - s.stops) < 0.08, "\(level): \(found[0]), \(s.stops)")
        }
    }
}
