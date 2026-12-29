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
        /// Whether to go by how the phone was turned, which movies of Gossamer Capture tell.
        public var usesMotion = true
        /// Whether to start from where the phone found itself to be while it filmed, instead of asking the network.
        public var usesPoses = true
        public init() {}
    }
}
