import AVFoundation
import GossamerCore

extension CaptureWriter
{
    public struct Setup
    {
        public var url: URL
        /// Its lenses tell the size of each video.
        public var info: CaptureInfo
        public var frameRate: Int
        /// Size of LiDAR's pictures, if there are any
        public var depth: CMVideoDimensions?
        public var hasSound: Bool
        /// How often to turn stored pixels a quarter clockwise to have them upright
        public var quarterTurns = 0
        /// What frames and sound are timed by: the session's `synchronizationClock`
        public var clock: CMClock
        /// Second 0 of the movie, by the clock of `hostNanoseconds`. May be in the past, if this phone joined late.
        public var start: Int64

        public init(url: URL, info: CaptureInfo, frameRate: Int, depth: CMVideoDimensions?, hasSound: Bool, clock: CMClock, start: Int64)
        {
            self.url = url
            self.info = info
            self.frameRate = frameRate
            self.depth = depth
            self.hasSound = hasSound
            self.clock = clock
            self.start = start
        }
    }
}
