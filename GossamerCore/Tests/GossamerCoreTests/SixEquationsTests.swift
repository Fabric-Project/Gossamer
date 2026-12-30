import Testing
import simd

@testable import GossamerCore

@Suite struct SixEquationsTests
{
    @Test func matchesNormalEquations()
    {
        var random = SeededRandom(state: 3)
        var normal = NormalEquations(6)
        var six = SixEquations()
        for _ in 0..<200
        {
            let derivatives = (0..<6).map { _ in Double.random(in: -5...5, using: &random) }
            let error = Double.random(in: -2...2, using: &random)
            let weight = Double.random(in: 0.1...1, using: &random)
            normal.add(derivatives, error, weight: weight)
            six.add(SIMD8(derivatives + [0, 0]), error, weight: weight)
        }
        normal.hold(5, spread: 0.03, offset: 0.1)
        six.hold(5, spread: 0.03, offset: 0.1)
        normal.damp(1e-3)
        six.damp(1e-3)
        let solution = six.solved()
        #expect(solution != nil)
        #expect(solution.map { all in (0..<6).map { all[$0] } } == normal.solved())
    }

    @Test func unsolvableIsNil()
    {
        #expect(SixEquations().solved() == nil)
    }

    @Test func tooFewMatchesKeepNone()
    {
        let camera = Camera(
            rotation: ([1, 0, 0], [0, 1, 0], [0, 0, 1]), translation: .zero, focal: [500, 500], center: [320, 240], width: 640, height: 480)
        var other = camera
        other.translation = [-1, 0, 0]
        let positions = (0..<11).map { SIMD2<Float>(Float($0) * 50 + 20, Float($0 * 37 % 400)) }
        #expect(PairGeometry.inliers(positions, positions, from: camera, to: other) == [])
    }

    @Test func bundledLinesAgreeWithSingleOnes() throws
    {
        var random = SeededRandom(state: 5)
        func camera(_ angle: Float, _ x: Float) -> Camera
        {
            Camera(
                rotation: ([cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]), translation: [x, 0.1, 0.2], focal: [500, 510],
                center: [320, 240], width: 640, height: 480)
        }
        let (from, to) = (camera(0, 0), camera(0.2, -1))
        let positions = (0..<100).map { _ in SIMD2<Float>(.random(in: 0...640, using: &random), .random(in: 0...480, using: &random)) }
        let others = positions.map { $0 + SIMD2(.random(in: -9...9, using: &random), .random(in: -9...9, using: &random)) }
        let matches = PairMatches(positions, others, from: from, to: to)
        let motion = try #require(PairMotion(from: from, to: to))
        let lines = (0..<8).map { PairLines(motion.moved(by: SIMD8(0.01 * Double($0), 0, 0.02, 0, 0.1, 0.01 * Double($0), 0, 0))) }
        let bundle = PairLineBundle { lines[$0] }
        for match in matches.indices
        {
            let together = matches.errors(bundle, match)
            #expect((0..<8).map { together[$0] } == lines.map { matches.error($0, match) })
        }
    }
}
