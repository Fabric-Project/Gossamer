#if os(macOS) // Moving splats are only made on Macs.
    import CoreMedia
    private import SwiftTimecodeCore // Its operators would slow down compiling all others.

    /// The SMPTE timecode of a moment, from which that of others follows
    public struct MovieTimecode: Sendable
    {
        /// Seconds since midnight
        let start: Double
        private let rate: TimecodeFrameRate

        /// Gossamer Capture's timecode counts finer than any that SMPTE knows. Those count the video's frames, in whole numbers per second.
        init?(start: Double, frameDuration: CMTime, isDrop: Bool, videoRate: Double)
        {
            let whole = CMTime(value: 1, timescale: Int32(min(max(videoRate.rounded(), 1), 1000)))
            guard
                let rate = TimecodeFrameRate(frameDuration: frameDuration, drop: isDrop) ?? TimecodeFrameRate(frameDuration: whole, drop: false)
            else
            {
                return nil
            }
            self.init(start: start, rate: rate)
        }

        private init(start: Double, rate: TimecodeFrameRate)
        {
            self.start = start
            self.rate = rate
        }

        /// That of the moment `seconds` later
        func later(by seconds: Double) -> MovieTimecode
        {
            MovieTimecode(start: start + seconds, rate: rate)
        }

        /// How many frames make up a second of timecode
        public var framesPerSecond: Int { Int(framesPerRealSecond.rounded()) }
        private var framesPerRealSecond: Double { Double(rate.rate.numerator) / Double(rate.rate.denominator) }

        /// The number since midnight of the frame that shows at `moment`, in seconds
        public func frame(at moment: Double) -> Int
        {
            // Rounding must not lead to the frame before.
            Int(((start + moment) * framesPerRealSecond + 0.01).rounded(.down))
        }

        /// When a frame begins, in seconds
        public func moment(of frame: Int) -> Double
        {
            Double(frame) / framesPerRealSecond - start
        }

        /// Like 20:00:12:05, or 20:00:12;05 if it drops frames
        public func text(of frame: Int) -> String
        {
            Timecode(.frames(frame), at: rate, by: .wrapping).stringValue()
        }

        public func text(at moment: Double) -> String
        {
            text(of: frame(at: moment))
        }
    }
#endif
