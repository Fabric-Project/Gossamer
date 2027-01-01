@testable import GossamerCore
import Testing

/// Which points the first solves go by
struct LeadingPointsTests
{
    private func points(_ count: Int, in photos: [Int]) -> [(Track, SIMD3<Float>)]
    {
        [(Track, SIMD3<Float>)](
            repeating: (Track(observations: photos.map { .init(photo: $0, position: .zero) }), .zero), count: count)
    }

    private func count(_ points: [(Track, SIMD3<Float>)], in photos: [Int]) -> Int
    {
        points.count { $0.0.observations.map(\.photo) == photos }
    }

    @Test func prefersPointsInManyPhotos()
    {
        let chosen = CameraRefiner.leading(points(500, in: [0, 1, 2]) + points(500, in: [0, 1, 2, 3]), perPhoto: 200, perPair: 10)
        #expect(chosen.count == 200 && count(chosen, in: [0, 1, 2, 3]) == 200)
    }

    /// Both sets have plenty of their own, and only these few points say where one is in the other.
    @Test func keepsWhatTiesTwoSetsTogether()
    {
        let all = points(500, in: [0, 1, 2]) + points(500, in: [3, 4, 5]) + points(8, in: [2, 3])
        let chosen = CameraRefiner.leading(all, perPhoto: 200, perPair: 10)
        #expect(chosen.count == 408 && count(chosen, in: [2, 3]) == 8)
    }

    @Test func keepsAllOfAFewPoints()
    {
        #expect(CameraRefiner.leading(points(50, in: [0, 1, 2])).count == 50)
        #expect(CameraRefiner.leading([]).isEmpty)
    }
}
