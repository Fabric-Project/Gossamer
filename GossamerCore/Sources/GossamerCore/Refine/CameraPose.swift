import GossamerTracking
import simd

/// Where a camera is and how it is turned, in the precision that solving needs.
struct CameraPose
{
    /// From the scene to the camera
    var rotation: simd_double3x3
    var translation: SIMD3<Double>

    init(rotation: simd_double3x3, translation: SIMD3<Double>)
    {
        self.rotation = rotation
        self.translation = translation
    }

    func applied(to camera: Camera) -> Camera
    {
        var result = camera
        let rows = rotation.transpose
        result.rotation = (SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2]))
        result.translation = SIMD3(translation)
        return result
    }

    /// Changed by a turn and a shift, 3 values each. The last 2 values mean nothing.
    func moved(by change: SIMD8<Double>) -> CameraPose
    {
        let step = turn(SIMD3(change[0], change[1], change[2]))
        return CameraPose(
            rotation: step * rotation, translation: step * translation + SIMD3(change[3], change[4], change[5]))
    }
}
