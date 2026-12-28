import Accelerate
import Foundation
import GossamerTracking
import simd

extension BundleAdjuster
{
    /// `center` is the principal point, relative to the center of the image.
    struct Pose
    {
        var r: simd_double3x3
        var t: SIMD3<Double>
        var center: SIMD2<Double>
    }
}
