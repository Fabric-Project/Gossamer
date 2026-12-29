import Foundation
import GossamerTracking
import simd

extension PoseAveraging
{
    /// From the world to the camera.
    struct Pose { var rotation: simd_quatd, translation: SIMD3<Double> }
}
