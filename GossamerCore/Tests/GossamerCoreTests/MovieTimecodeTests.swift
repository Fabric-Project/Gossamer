#if os(macOS)
    import CoreMedia
    import Testing

    @testable import GossamerCore

    struct MovieTimecodeTests
    {
        @Test func countsFramesOfTheVideoWhenTimecodeIsFiner() throws
        {
            // As Gossamer Capture writes it, at 20:00:12.5
            let code = try #require(
                MovieTimecode(start: 72012.5, frameDuration: CMTime(value: 1, timescale: 240), isDrop: false, videoRate: 29.98))
            #expect(code.framesPerSecond == 30)
            #expect(code.text(at: 0) == "20:00:12:15")
            #expect(code.later(by: 1).text(at: 0.5) == "20:00:14:00")
        }

        @Test func dropsFramesLikeBroadcasters() throws
        {
            let duration = CMTime(value: 1001, timescale: 30000)
            let dropping = try #require(MovieTimecode(start: 0, frameDuration: duration, isDrop: true, videoRate: 29.97))
            #expect(dropping.text(of: 1799) == "00:00:59;29")
            #expect(dropping.text(of: 1800) == "00:01:00;02")
            let counting = try #require(MovieTimecode(start: 0, frameDuration: duration, isDrop: false, videoRate: 29.97))
            #expect(counting.text(of: 1800) == "00:01:00:00")
        }

        @Test(arguments: [(1, 24), (1, 25), (1001, 24000), (1001, 60000)]) func findsFramesAgain(_ duration: (Int64, Int32)) throws
        {
            let code = try #require(
                MovieTimecode(
                    start: 36001.24, frameDuration: CMTime(value: duration.0, timescale: duration.1), isDrop: false, videoRate: 24))
            for moment in stride(from: 0.0, to: 20, by: 0.37)
            {
                let frame = code.frame(at: moment)
                #expect(code.frame(at: code.moment(of: frame)) == frame)
            }
        }

        @Test func startsOverAtMidnight() throws
        {
            let code = try #require(MovieTimecode(start: 86399, frameDuration: CMTime(value: 1, timescale: 25), isDrop: false, videoRate: 25))
            #expect(code.text(at: 1.2) == "00:00:00:05")
        }
    }
#endif
