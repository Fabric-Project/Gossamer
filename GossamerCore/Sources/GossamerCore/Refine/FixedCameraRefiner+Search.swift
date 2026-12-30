import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// Match `Search` and `Match` in Matching.metal.
    struct Search
    {
        var a, b, count, index: UInt32
        var low, width: SIMD2<Float>
        var band, similarity, ratio: Float
    }
}
