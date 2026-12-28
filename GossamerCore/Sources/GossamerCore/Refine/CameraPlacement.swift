import Foundation
import simd

/// Finds the camera that sees known 3D points at given positions in a photo, when many of the pairs may be wrong.
enum CameraPlacement
{
    /// `camera` provides the lens and image size. Nil if too few pairs agree on one camera.
    static func place(_ camera: Camera, points: [SIMD3<Float>], positions: [SIMD2<Float>], limit: Double = 8)
        -> (camera: Camera, inliers: [Int])?
    {
        guard points.count >= 12 else
        {
            return nil
        }
        let matches = PlacementPoints(camera, points, positions)
        guard let guess = matches.guess(within: limit), guess.count >= 12, let pose = matches.settle(guess.pose, within: limit) else
        {
            return nil
        }
        // Chance alone lets a few pairs agree, so ask for a fair number and a fair share.
        let inliers = matches.inliers(pose, within: limit / 2)
        guard inliers.count >= 25, inliers.count * 5 > points.count else
        {
            return nil
        }
        return (pose.applied(to: camera), inliers)
    }
}
