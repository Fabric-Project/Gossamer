import CoreGraphics
import Metal
import simd

/// How a lens bends straight lines: a ray at distance r from the center lands at r (1 + k1 r² + k2 r⁴), in units of the
/// focal length (COLMAP's RADIAL model).
public struct Distortion: Sendable, Equatable
{
    public var k1: Float = 0, k2: Float = 0
    public init(k1: Float = 0, k2: Float = 0)
    {
        self.k1 = k1
        self.k2 = k2
    }

    func apply(_ ray: SIMD2<Float>) -> SIMD2<Float>
    {
        let r2 = simd_length_squared(ray)
        return ray * (1 + r2 * (k1 + r2 * k2))
    }

    /// The ray that lands at `bent`.
    func undo(_ bent: SIMD2<Float>) -> SIMD2<Float>
    {
        guard self != Distortion() else
        {
            return bent
        }
        let target = Double(simd_length(bent))
        let k1 = Double(k1)
        let k2 = Double(k2)
        guard target > 0 else
        {
            return bent
        }
        var r = target
        for _ in 0..<20
        {
            let r2 = r * r
            let slope = 1 + r2 * (3 * k1 + r2 * 5 * k2)
            guard slope > 0.1 else
            {
                r *= 0.9
                continue
            } // Past the point where the model folds back
            let step = (r * (1 + r2 * (k1 + r2 * k2)) - target) / slope
            r -= step
            if abs(step) < 1e-9
            {
                break
            }
        }
        return bent * Float(r / target)
    }

    /// The farthest a pixel of this camera moves.
    func largestShift(_ camera: Camera) -> Float
    {
        let corner = camera.center / camera.focal
        return [corner, SIMD2(corner.x, 0), SIMD2(0, corner.y), corner * 0.7].map { simd_length((apply($0) - $0) * camera.focal) }.max()!
    }

    /// The widest view of the same size without distortion that has no empty pixels.
    func corrected(_ camera: Camera) -> Camera
    {
        let size = SIMD2(Float(camera.width), Float(camera.height))
        func fits(_ zoom: Float) -> Bool
        {
            (0...32).allSatisfy { i in
                let t = Float(i) / 32
                return [SIMD2(t, 0), SIMD2(t, 1), SIMD2(0, t), SIMD2(1, t)].allSatisfy { edge in
                    let ray = (edge * size - camera.center) / (camera.focal * zoom)
                    let r2 = simd_length_squared(ray)
                    guard 1 + r2 * (3 * k1 + r2 * 5 * k2) > 0.1 else
                    {
                        return false
                    }
                    let at = apply(ray) * camera.focal + camera.center
                    return at.x >= -0.01 && at.y >= -0.01 && at.x <= size.x + 0.01 && at.y <= size.y + 0.01
                }
            }
        }
        var low = Float(0.5)
        var high = Float(2) // `high` always fits
        for _ in 0..<20
        {
            let middle = (low + high) / 2
            if fits(middle)
            {
                high = middle
            }
            else
            {
                low = middle
            }
        }
        var copy = camera
        copy.focal *= high
        return copy
    }
}
