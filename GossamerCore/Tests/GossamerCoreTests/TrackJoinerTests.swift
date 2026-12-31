import Testing
import simd

@testable import GossamerCore

@Suite struct TrackJoinerTests
{
    @Test func neverJoinsTwoFeaturesOfOnePhoto()
    {
        var joiner = TrackJoiner(photoOf: [0, 1, 0])
        joiner.join(0, 1)
        joiner.join(1, 2)
        #expect(joiner.chains == [[0, 1]])
    }

    /// Photos 0 and 64 are not told apart by what is looked at first.
    @Test func photosThatShareABitStillJoin()
    {
        var joiner = TrackJoiner(photoOf: Array(0..<65))
        joiner.join(0, 64)
        #expect(joiner.chains == [[0, 64]])
    }

    /// Chains that grew by joining still know all their photos.
    @Test func longChainsKeepTheirPhotosApart()
    {
        var joiner = TrackJoiner(photoOf: [0, 1, 2, 3, 1])
        joiner.join(0, 1)
        joiner.join(2, 3)
        joiner.join(0, 2)
        joiner.join(3, 4)
        #expect(joiner.chains.map { $0.sorted() } == [[0, 1, 2, 3]])
    }

    @Test func equalAnglesKeepTheirOrder()
    {
        var first = Features()
        first.positions = [[1, 1]]
        first.colors = [[0, 0, 0]]
        var second = Features()
        second.positions = [[2, 2], [3, 3]]
        second.colors = [[0, 0, 0], [0, 0, 0]]
        let matches: [FeatureMatcher.Match] = [.init(a: 0, b: 1, angle: 0.2), .init(a: 0, b: 0, angle: 0.2)]
        let tracks = CameraRefiner.tracks([first, second], [first.positions, second.positions], [(0, 1)], [matches])
        #expect(tracks.count == 1)
        #expect(tracks[0].observations.map(\.feature) == [0, 1])
    }
}
