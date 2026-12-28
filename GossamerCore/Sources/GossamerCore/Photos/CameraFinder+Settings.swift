import Foundation
import Metal
import simd

extension CameraFinder
{
    public struct Settings: Sendable
    {
        /// How many photos the network places, or nil for what suits it, and how many partners each photo is compared with.
        public var core: Int?, neighbors = 24
        /// Longest side of the photos in which details are matched.
        public var matchingSize = 1600
        public var matches = MatchCount.fast
        /// How often photos that could not be tied to the rest are placed again.
        public var retries = 1
        public init() {}
    }
}
