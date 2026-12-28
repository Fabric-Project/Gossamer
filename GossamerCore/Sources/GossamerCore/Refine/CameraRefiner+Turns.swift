import Foundation
import simd

extension CameraRefiner
{
    /// Median difference in degrees between how a photo is turned from the others in `cameras`, and in `start`.
    static func turnedAway(_ photo: Int, _ camera: Camera, _ start: [Camera?], _ cameras: [Camera?]) -> Float
    {
        guard let before = start[photo] else
        {
            return 0
        }
        let angles = cameras.indices.compactMap { i -> Float? in
            guard i != photo, let a = start[i], let b = cameras[i] else
            {
                return nil
            }
            let r = simd_quatd((before.matrix * a.matrix.transpose).transpose * (camera.matrix * b.matrix.transpose))
            return Float(2 * atan2(simd_length(r.imag), abs(r.real)) * 180 / .pi)
        }
        return angles.isEmpty ? 0 : PoseComparison.median(angles)
    }
}
