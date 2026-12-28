import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    struct Result
    {
        var cameras: [Camera]
        var distortions: [Distortion]
        var pairs: [(Int, Int)]
        var matches: [[Match]]
    }
}
