import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    struct Found
    {
        var index: UInt32
        var best, second: Float
    }
}
