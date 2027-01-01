import Testing
import simd

@testable import GossamerCore

@Suite struct PairGeometryTests
{
    private static let size = SIMD2<Float>(1560, 1040)

    private static func camera(turnedBy angle: Float, at position: SIMD3<Float>, focal: Float = 1600) -> Camera
    {
        let rows = (SIMD3<Float>(cos(angle), 0, sin(angle)), SIMD3<Float>(0, 1, 0), SIMD3<Float>(-sin(angle), 0, cos(angle)))
        let shift = -SIMD3(simd_dot(rows.0, position), simd_dot(rows.1, position), simd_dot(rows.2, position))
        return Camera(
            rotation: rows, translation: shift, focal: [focal, focal], center: size / 2, width: Int(size.x), height: Int(size.y))
    }

    /// Where two cameras see the same things, to a pixel or so. Every tenth match is wrong, but not by much.
    private static func matches(_ count: Int, _ from: Camera, _ to: Camera) -> (a: [SIMD2<Float>], b: [SIMD2<Float>])
    {
        var random = SeededRandom(state: 7)
        var found: (a: [SIMD2<Float>], b: [SIMD2<Float>]) = ([], [])
        while found.a.count < count
        {
            let place = SIMD3<Float>(
                .random(in: -0.9...0.9, using: &random), .random(in: -0.7...0.7, using: &random), .random(in: 5...6, using: &random))
            guard let a = from.project(place), let b = to.project(place), all(a .> 0), all(b .> 0), all(a .< size), all(b .< size) else
            {
                continue
            }
            let error: Float = found.a.count % 10 == 0 ? 30 : 1.5
            found.a.append(a)
            found.b.append(b + SIMD2(.random(in: -error...error, using: &random), .random(in: -error...error, using: &random)))
        }
        return found
    }

    /// The more matches there were, the further they once drove the zoom away, for that made every error look smaller. Many pairs lost all matches by it.
    @Test(arguments: [300, 3000]) func rightZoomStays(count: Int) throws
    {
        let from = Self.camera(turnedBy: 0, at: .zero)
        let to = Self.camera(turnedBy: 0.07, at: [0.35, 0.02, 0.01])
        let (a, b) = Self.matches(count, from, to)
        let matches = PairMatches(a, b, from: from, to: to)
        var motion = try #require(PairMotion(from: from, to: to))
        for _ in 0..<8
        {
            motion = try #require(matches.improve(motion, within: 8))
        }
        #expect(abs(motion.zoom) < 0.01)
        #expect(PairGeometry.inliers(a, b, from: from, to: to).count * 10 > count * 8)
    }

    /// An error is a distance in the photo, so zooming alone may not change it.
    @Test func zoomKeepsTheSizeOfErrors() throws
    {
        let from = Self.camera(turnedBy: 0, at: .zero)
        let to = Self.camera(turnedBy: 0, at: [0, 1, 0])
        let matches = PairMatches([[700, 300]], [[705, 500]], from: from, to: to)
        let motion = try #require(PairMotion(from: from, to: to))
        let zoomed = motion.moved(by: SIMD8(0, 0, 0, 0, 0, 0.7, 0, 0))
        // Seen from above one another, things move up or down only, whatever the zoom.
        #expect(abs(abs(matches.error(PairLines(zoomed), 0)) - abs(matches.error(PairLines(motion), 0))) < 1e-6)
    }
}
