import Accelerate
import Foundation
import GossamerTracking
import simd

extension BundleAdjuster
{
    struct State
    {
        var poses: [Pose]
        var lenses: [LensValues]
        var points: [SIMD3<Double>]
    }
}
