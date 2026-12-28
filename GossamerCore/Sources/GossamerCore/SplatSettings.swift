import Foundation
import Metal
import simd

/// What the user can choose.
public struct SplatSettings: Sendable
{
    /// Longest side in pixels of the photos to train on, nil for full size. Larger is sharper, slower and takes more memory.
    /// Finding cameras does not depend on it.
    public var longestSide: Int? = 1600
    /// How many details are compared to find the cameras.
    public var matches = MatchCount.fast
    /// How often photos that could not be tied to the rest are placed again.
    public var retries = 1
    public var training = {
        var o = TrainingOptions()
        o.learnsCameras = true
        return o
    }()
    /// Keeps some photos out of training, to see how well the splat shows views it never learned from
    public var holdsOut = false
    public init() {}
}
