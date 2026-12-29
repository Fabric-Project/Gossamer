import Foundation
import Metal
import simd

/// A pinhole camera, x right, y down, z forward (COLMAP). Pixel centers sit at +0.5.
public struct Camera: Sendable
{
    /// Rows of the world-to-camera rotation.
    public var rotation: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
    public var translation: SIMD3<Float>
    public var focal: SIMD2<Float>
    public var center: SIMD2<Float>
    public var width: Int
    public var height: Int
    /// Seconds into the clip.
    public var time: Float = 0

    public init(
        rotation: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) = ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
        translation: SIMD3<Float> = .zero, focal: SIMD2<Float>, center: SIMD2<Float>,
        width: Int, height: Int
    )
    {
        self.rotation = rotation
        self.translation = translation
        self.focal = focal
        self.center = center
        self.width = width
        self.height = height
    }

    /// The same view at another image size.
    public func resized(width: Int, height: Int) -> Camera
    {
        let scale = SIMD2(Float(width) / Float(self.width), Float(height) / Float(self.height))
        var result = Camera(
            rotation: rotation, translation: translation, focal: focal * scale, center: center * scale, width: width, height: height)
        result.time = time
        return result
    }

    /// Where a point of the world appears in the image. Nil behind the camera.
    func project(_ p: SIMD3<Float>) -> SIMD2<Float>?
    {
        let q = SIMD3(simd_dot(rotation.0, p), simd_dot(rotation.1, p), simd_dot(rotation.2, p)) + translation
        return q.z > 1e-6 ? focal * SIMD2(q.x, q.y) / q.z + center : nil
    }

    /// Camera center in world space.
    public var position: SIMD3<Float>
    {
        -(rotation.0 * translation.x + rotation.1 * translation.y + rotation.2 * translation.z)
    }
}
