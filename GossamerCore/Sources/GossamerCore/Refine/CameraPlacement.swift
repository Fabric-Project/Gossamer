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
        guard let guess = matches.guess(within: limit), guess.count >= 12 else
        {
            return nil
        }
        // Chance alone lets a few pairs agree, so ask for a fair number and a fair share.
        guard let found = settle(guess.pose.applied(to: camera), matches, within: limit), found.inliers.count >= 25,
            found.inliers.count * 5 > points.count
        else
        {
            return nil
        }
        return found
    }

    /// The same for a photo of which is known how it is turned, to a few degrees. Two points are enough to tell where it was taken, so fewer
    /// matches do.
    static func place(_ camera: Camera, turned turn: simd_float3x3, points: [SIMD3<Float>], positions: [SIMD2<Float>], limit: Float = 24)
        -> (camera: Camera, inliers: [Int])?
    {
        guard points.count >= 12, let start = TurnedPlacement(camera, turn, points, positions).find(within: limit) else
        {
            return nil
        }
        guard let exact = settle(start, PlacementPoints(camera, points, positions), within: Double(limit)),
            TurnGuide.degrees(turn, simd_float3x3(exact.camera.matrix)) < 5
        else
        {
            return nil
        }
        return exact.inliers.count >= 12 && exact.inliers.count * 5 > points.count ? exact : nil
    }

    /// Moves a camera that is about right to where most points agree, and tells which those are.
    private static func settle(_ camera: Camera, _ matches: PlacementPoints, within limit: Double) -> (camera: Camera, inliers: [Int])?
    {
        let start = CameraPose(rotation: camera.matrix, translation: SIMD3<Double>(camera.translation))
        guard let pose = matches.settle(start, within: limit) else
        {
            return nil
        }
        return (pose.applied(to: camera), matches.inliers(pose, within: 4))
    }
}
