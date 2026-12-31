#if os(macOS)
    import CoreMedia
    import Foundation
    import Testing

    @testable import GossamerCore

    /// Which clock wins if timecode says that two movies start together, but sound says 160 ms apart
    struct LineUpTests
    {
        private static func movies(takes: [UUID?]) throws -> [MovieTracks]
        {
            var random = SeededGenerator(state: 1)
            let noise = (0..<24000).map { _ in Float.random(in: -1...1, using: &random) }
            let code = try #require(
                MovieTimecode(start: 3600, frameDuration: CMTime(value: 1, timescale: 240), isDrop: false, videoRate: 30))
            return [0, 1280].enumerated().map { i, lost in
                MovieTracks(length: 3, frameRate: 30, code: code, sound: Array(noise.dropFirst(lost)), take: takes[i])
            }
        }

        @Test func phonesOfOneTakeTrustTheirSharedClock() throws
        {
            let take = UUID()
            let (starts, clock) = try MovieSet.lineUp(try Self.movies(takes: [take, take]), by: nil)
            #expect(clock == .timecode && starts == [0, 0])
        }

        @Test func soundStillWinsForTheSameTakeIfWanted() throws
        {
            let take = UUID()
            let (starts, clock) = try MovieSet.lineUp(try Self.movies(takes: [take, take]), by: .sound)
            #expect(clock == .sound && abs(abs(starts[0] - starts[1]) - 0.16) < 0.001)
        }

        @Test func soundCorrectsClocksThatWereNeverSet() throws
        {
            for takes in [[nil, nil], [UUID(), UUID()], [UUID(), nil]] as [[UUID?]]
            {
                let (starts, clock) = try MovieSet.lineUp(try Self.movies(takes: takes), by: nil)
                #expect(clock == .sound && abs(abs(starts[0] - starts[1]) - 0.16) < 0.001)
            }
        }
    }
#endif
