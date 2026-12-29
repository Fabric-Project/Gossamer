import Foundation
import GossamerTracking
import simd

extension PoseAveraging
{
    struct Pair
    {
        var i, j: Int, rotation: simd_double3x3, translation: SIMD3<Double>, turnCertainty, moveCertainty: simd_double3x3
    }
}
