import Foundation
import Testing
import simd

@testable import GossamerCore

@Suite(.enabled(if: Benchmark.isDownloaded)) struct InitialSplatsTests
{
    static let points = try! ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images").points

    @Test func neighborDistancesMatchBruteForce()
    {
        let positions = Self.points.prefix(3000).map(\.position)
        let actual = meanSquaredNeighborDistances(positions)
        for i in stride(from: 0, to: positions.count, by: 37)
        {
            let nearest = positions.indices.filter { $0 != i }.map { simd_distance_squared(positions[$0], positions[i]) }.sorted()[0..<3]
            let expected = nearest.reduce(0, +) / 3
            #expect(abs(actual[i] - expected) <= expected * 1e-4)
        }
    }

    @Test func everyPointAndSixBoundingFacesBecomeSplats() throws
    {
        let splats = initialSplats(Self.points)
        #expect(splats.count == Self.points.count + 6 * 16 * 16)
        let low = Self.points.map(\.position).reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }
        let high = Self.points.map(\.position).reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }
        let faces = splats.filter { abs($0.opacityLogit - log(0.05 / 0.95)) < 1e-5 }
        #expect(faces.count == 6 * 16 * 16)
        #expect(faces.allSatisfy { any($0.position .== low .| $0.position .== high) })
        let first = try #require(splats.first { $0.position == Self.points[0].position })
        #expect(simd_distance(0.5 + 0.2820948 * first.dc, SIMD3<Float>(Self.points[0].color) / 255) < 1e-5)
        #expect(abs(1 / (1 + exp(-first.opacityLogit)) - 0.2) < 1e-6)
    }

    @Test func mortonOrderKeepsNeighborsTogether()
    {
        let positions = Self.points.map(\.position)
        func pathLength(_ order: [Int]) -> Float
        {
            zip(order, order.dropFirst()).reduce(0) { $0 + simd_distance(positions[$1.0], positions[$1.1]) }
        }
        let order = mortonOrder(positions)
        #expect(Set(order).count == positions.count)
        #expect(pathLength(order) * 5 < pathLength(Array(positions.indices)))
    }
}
