import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// The rays of both cameras to their matches
    struct Sight { var a, b: [SIMD3<Double>] }
}
