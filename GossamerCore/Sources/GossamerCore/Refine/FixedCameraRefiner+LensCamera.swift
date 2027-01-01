import simd

extension FixedCameraRefiner.Lens
{
    init(_ camera: Camera, _ distortion: Distortion)
    {
        self.init(
            rotation: camera.matrix, position: SIMD3(camera.position), focal: SIMD2(camera.focal), center: SIMD2(camera.center),
            bend: SIMD2(Double(distortion.k1), Double(distortion.k2)))
    }

    /// The pixel that shows a place, whether or not it is inside the picture. Nil behind the camera, and where the lens bends so much that the model
    /// folds back.
    func project(_ place: SIMD3<Double>) -> SIMD2<Double>?
    {
        let there = rotation * (place - position)
        guard there.z > 1e-6 else
        {
            return nil
        }
        let flat = SIMD2(there.x, there.y) / there.z
        let square = simd_length_squared(flat)
        guard 1 + square * (3 * bend.x + square * 5 * bend.y) > 0.1 else
        {
            return nil
        }
        return flat * (1 + square * (bend.x + square * bend.y)) * focal + center
    }
}
