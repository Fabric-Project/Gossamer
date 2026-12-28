import Dispatch
import Foundation
import Metal
import simd

public struct TrainingProgress: Sendable
{
    public var iteration, iterations, splatCount: Int
    public var seconds: Double
    /// Mean of the last iterations, for one alone depends on which photos it saw. Rises when the photos get larger, as they then show more.
    public var loss: Double
}
