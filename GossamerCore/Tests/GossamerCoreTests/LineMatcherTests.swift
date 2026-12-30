import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct LineMatcherTests
{
    private typealias Lens = FixedCameraRefiner.Lens
    private static let count = 1500
    private static let lenses = [lens(turned: 0, from: .zero), lens(turned: -0.25, from: [1, 0.2, 0.1])]

    private static func lens(turned angle: Double, from position: SIMD3<Double>) -> Lens
    {
        let turn = simd_double3x3(simd_quatd(angle: angle, axis: [0, 1, 0]))
        return Lens(rotation: turn, position: position, focal: [1000, 1000], center: [800, 450], bend: [0.02, -0.01])
    }

    /// Leaving out details that can't be similar enough must not lose any match that comparing them all finds, nor add any.
    @Test(arguments: [4.0, 16, 50]) func findsWhatComparingAllDoes(band: Double) throws
    {
        var random = SeededRandom(state: 5)
        let features = Self.features(&random)
        let pixels = features.map { $0.positions.map { SIMD2<Double>($0) } }
        let matcher = try FixedCameraRefiner.LineMatcher([features], [pixels], gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        let found = try matcher.match(Self.lenses, [(0, 1)], moments: [0], band: band).matches[0]
        let expected = Self.matches(features, pixels, band)
        #expect(expected.count > 300 && expected.count < 1400, "\(expected.count)")
        let wrong = Set(found.map { SIMD2($0.a, $0.b) }).symmetricDifference(expected)
        #expect(wrong.count <= 1, "\(wrong.count) of \(expected.count)") // One may lie exactly on the edge of its band.
    }

    /// The same details in both photos, more or less alike, and all in a few families, so that others are nearly as similar
    private static func features(_ random: inout SeededRandom) -> [Features]
    {
        let families = (0..<40).map { _ in (0..<128).map { _ in Float.random(in: 0...1, using: &random) } }
        var result = [Features(), Features()]
        for _ in 0..<count
        {
            let point = SIMD3(
                Double.random(in: -2...2, using: &random), .random(in: -1.2...1.2, using: &random), .random(in: 3...6, using: &random))
            let family = families.randomElement(using: &random)!
            let own = family.map { $0 + .random(in: 0...1.5, using: &random) }
            let noise = Float.random(in: 0...1.2, using: &random)
            for (camera, lens) in lenses.enumerated()
            {
                let seen = lens.rotation * (point - lens.position)
                let flat = SIMD2(seen.x, seen.y) / seen.z
                let square = simd_length_squared(flat)
                let at = flat * (1 + square * (lens.bend.x + square * lens.bend.y)) * lens.focal + lens.center
                result[camera].positions.append(SIMD2(at))
                result[camera].descriptors += descriptor(own.map { max($0 + .random(in: -noise...noise, using: &random), 0) })
            }
        }
        return result
    }

    private static func descriptor(_ values: [Float]) -> [UInt8]
    {
        let length = values.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return values.map { UInt8(min($0 / length * 512, 255)) }
    }

    private static func matches(_ features: [Features], _ pixels: [[SIMD2<Double>]], _ band: Double) -> Set<SIMD2<Int>>
    {
        let rays = zip(lenses, pixels).map { $0.rays($1) }
        let essential = lenses[0].essential(to: lenses[1])
        let there = rays[1].map { SIMD2($0.x, $0.y) * lenses[1].focal }
        let best = rays[0].indices.map { a -> (b: Int, best: Float, isClear: Bool) in
            let line = essential * rays[0][a]
            let side = SIMD2(line.x, line.y) / lenses[1].focal
            let near = there.indices.filter { abs(simd_dot(side, there[$0]) + line.z) / simd_length(side) < band }
            let similar = near.map { (b: $0, similarity: similarity(features, a, $0)) }
            guard let first = similar.max(by: { ($0.similarity, $1.b) < ($1.similarity, $0.b) }) else
            {
                return (0, -1, false)
            }
            let others = similar.filter { simd_distance(there[$0.b], there[first.b]) > 8 }
            let second = others.map(\.similarity).max() ?? -1
            let isClear = first.similarity > 0.75 && (2 - 2 * first.similarity).squareRoot() < 0.7 * (2 - 2 * second).squareRoot()
            return (first.b, first.similarity, isClear)
        }
        let clear = best.indices.filter { best[$0].isClear }
        return Set(
            clear.filter { a in
                !best.indices.contains { $0 != a && best[$0].b == best[a].b && best[$0].best > best[a].best }
                    && lenses[0].isInFront(lenses[1], rays[0][a], rays[1][best[a].b])
            }.map { SIMD2($0, best[$0].b) })
    }

    private static func similarity(_ features: [Features], _ a: Int, _ b: Int) -> Float
    {
        let sum = (0..<128).reduce(0) { $0 + Int(features[0].descriptors[a * 128 + $1]) * Int(features[1].descriptors[b * 128 + $1]) }
        return Float(sum) / 262144
    }
}
