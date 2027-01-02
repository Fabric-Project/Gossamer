#if os(macOS)
    import AVFoundation
    import Foundation
    import Testing

    @testable import GossamerCore

    @Suite struct MovieFramesTests
    {
        /// Phones' shutters open at different times, and one films a little faster.
        @Test func picksTheFrameThatBeginsClosest()
        {
            let first = MovieFrames(starts: (0..<600).map { 0.0088 + Double($0) / 59.994 }, length: 10, frameRate: 59.994)
            let other = MovieFrames(starts: (0..<600).map { 0.0059 + Double($0) / 60.009 }, length: 10, frameRate: 60.009)
            for i in 6..<540
            {
                let moment = Double(i) / 60
                for frames in [first, other]
                {
                    let start = frames.middle(closestTo: moment) - frames.interval / 2
                    #expect(abs(start - moment) <= frames.interval / 2 + 1e-6)
                    #expect(frames.starts.contains { abs($0 - start) < 1e-6 })
                }
            }
        }

        /// Two open their shutters just before the moments, one just after, and one between them.
        @Test func picksFramesThatBeginTogether() throws
        {
            let offsets = [0.014, 0.0155, 0.001, 0.004]
            let frames = offsets.map { offset in MovieFrames(starts: (0..<200).map { offset + Double($0) / 60 }, length: 3, frameRate: 60) }
            let count = offsets.count
            let set = try MovieSet(
                Array(repeating: URL(fileURLWithPath: "/none"), count: count), tracks: Array(repeating: nil, count: count),
                starts: [0, 0, 0, 0], lengths: Array(repeating: 3, count: count), frameRates: Array(repeating: 60, count: count), frames: frames,
                clocks: Array(repeating: .timecode, count: count), shared: Array(0..<count),
                codes: Array(repeating: nil, count: count), nudges: [0, 0, 0, 0])
            var last = [Double](repeating: -1, count: count)
            for k in 1..<170
            {
                let begins = (0..<count).map { set.frameTime($0, Double(k) / 60).seconds - 0.5 / 60 }
                #expect(begins.max()! - begins.min()! < 0.0068)
                #expect(zip(begins, last).allSatisfy { $0 > $1 + 0.01 })
                last = begins
            }
        }

        @Test func neverLeavesTheMovie()
        {
            let frames = MovieFrames(starts: [0, 0.01, 0.03], length: 0.05, frameRate: 50)
            #expect(abs(frames.middle(closestTo: -1) - 0.005) < 1e-9)
            #expect(abs(frames.middle(closestTo: 9) - 0.04) < 1e-9)
            #expect(MovieFrames(starts: nil, length: 2, frameRate: 30).starts.count == 60)
        }

        /// `GOSSAMER_TAKE=/a.mov:/b.mov swift test -c release -Xswiftc -enable-testing --filter framesOfATakeAreClose`
        @Test(.enabled(if: ProcessInfo.processInfo.environment["GOSSAMER_TAKE"] != nil))
        func framesOfATakeAreClose() throws
        {
            let paths = try #require(ProcessInfo.processInfo.environment["GOSSAMER_TAKE"]).split(separator: ":")
            let set = try MovieSet(paths.map { URL(fileURLWithPath: String($0)) })
            #expect(set.clocks.allSatisfy { $0 == .timecode })
            var spreads: [Double] = []
            for k in stride(from: 1.0, to: set.length - 1, by: 4)
            {
                let starts = try set.movies.indices.map { i in
                    let read = try Movie.timedFrames(set.movies[i], track: set.tracks[i], [set.frameTime(i, k)], longestSide: 64)
                    return read[0].start - set.starts[i] - k
                }
                #expect(starts.allSatisfy { abs($0) < 1 / set.frameRates.min()! + 1e-4 })
                spreads.append(starts.max()! - starts.min()!)
            }
            spreads.sort()
            print("spread in ms: median \(spreads[spreads.count / 2] * 1000), most \(spreads.last! * 1000)")
        }
    }
#endif
