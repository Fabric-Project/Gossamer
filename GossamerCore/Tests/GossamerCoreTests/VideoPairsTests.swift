import Testing

@testable import GossamerCore

struct VideoPairsTests
{
    /// Frames of the second video look so much like each other that they'd never be compared with the first.
    @Test func eachVideoIsTiedToTheOthers()
    {
        let embeddings: [[Float]] = [[1, 0], [1, 0.01], [1, 0.02], [0, 1], [0.01, 1], [0.02, 1]]
        let videos = [0, 0, 0, 1, 1, 1]
        func bridges(_ pairs: [(Int, Int)]) -> Int
        {
            pairs.count { videos[$0.0] != videos[$0.1] }
        }
        #expect(bridges(CameraRefiner.similar(embeddings, neighbors: 2)) == 0)
        let tied = CameraRefiner.similar(embeddings, neighbors: 2, videos: videos, bridges: 1)
        #expect(bridges(tied) >= 3)
        #expect(tied.count - bridges(tied) == 6)
    }
}
