import CoreGraphics
import Foundation
import simd

/// A lens that shows so much that no flat picture could hold it. How far a detail is from the center tells its angle, not the tangent of it:
/// `focal` pixels per radian, bent by `distortion` (COLMAP's RADIAL_FISHEYE model).
public struct Fisheye: Sendable, Equatable
{
    /// Of the upright photo
    public var width, height: Int
    public var focal, center: SIMD2<Float>
    public var distortion = Distortion()
    /// Where the photo shows something, if that is a circle
    var middle = SIMD2<Float>.zero
    var radius = Float.infinity

    /// Farther to the side than any lens sees
    private static let widest: Float = 2.6

    /// Where the photo shows what lies in direction `d` (x right, y down, z ahead).
    func project(_ d: SIMD3<Float>) -> SIMD2<Float>
    {
        let across = SIMD2(d.x, d.y)
        let far = simd_length(across)
        return distortion.apply(far > 1e-9 ? across * (atan2(far, d.z) / far) : .zero) * focal + center
    }

    /// The direction of what the photo shows at `p`.
    func ray(_ p: SIMD2<Float>) -> SIMD3<Float>
    {
        let angles = distortion.undo((p - center) / focal)
        let angle = simd_length(angles)
        return SIMD3(angle > 1e-9 ? angles * (sin(angle) / angle) : angles, cos(angle))
    }

    /// Whether the photo shows direction `d`, at least `margin` pixels from where it ends.
    func sees(_ d: SIMD3<Float>, margin: Float = 0) -> Bool
    {
        let angle = atan2(simd_length(SIMD2(d.x, d.y)), d.z)
        let r2 = angle * angle
        guard angle < Self.widest, 1 + r2 * (3 * distortion.k1 + r2 * 5 * distortion.k2) > 0.1 else
        {
            return false
        }
        let p = project(d)
        return p.x >= margin && p.y >= margin && p.x <= Float(width) - margin && p.y <= Float(height) - margin
            && simd_distance(p, middle) <= radius - margin
    }

    func scaled(_ s: Float) -> Fisheye
    {
        var copy = self
        copy.focal = focal * s
        copy.center = center * s
        copy.middle = middle * s
        copy.radius = radius * s
        copy.width = Int((Float(width) * s).rounded())
        copy.height = Int((Float(height) * s).rounded())
        return copy
    }

    // MARK: Before the lens is solved

    /// About right for a photo of this size. `circle` is where it shows something, and `focal35` what the file says its focal length would be on a
    /// full-frame camera, or 0.
    init(width: Int, height: Int, circle: Circle? = nil, focal35: Double = 0)
    {
        self.width = width
        self.height = height
        let diagonal = simd_length(SIMD2(Float(width), Float(height)))
        if let circle
        {
            middle = circle.middle
            radius = circle.radius * 0.985 // Its rim is blurred
            focal = SIMD2(repeating: circle.radius / 1.66)
            center = circle.middle // Most show about 190 degrees
        }
        else
        {
            let angle = focal35 > 0 ? min(max(43.27 / 2 / Float(focal35), 0.9), 1.75) : 1.35 // From the center to a corner
            focal = SIMD2(repeating: diagonal / 2 / angle)
            center = SIMD2(Float(width), Float(height)) / 2
        }
    }

    // MARK: Flat pictures

    /// The flat pictures that together show what this lens saw: the front of a cube around the camera, and what is needed of the other sides. All are as
    /// sharp as the middle of the photo.
    func cuts() -> [Cut]
    {
        var wide = self // The guess may be off, so leave some room
        wide.focal *= 0.9
        let pixels = (focal.x + focal.y) / 2
        let most: Float = 1.35
        func reaches(_ d: SIMD2<Float>) -> Bool
        {
            wide.sees(SIMD3(d * most, 1)) || wide.sees(SIMD3(-d * most, 1))
        }
        // A front that is a little larger saves narrow sides.
        let limit = SIMD2(reaches([1, 0]) ? 1 : most, reaches([0, 1]) ? 1 : most)
        var result: [Cut] = []
        for side in Panorama.Side.allCases where side != .back
        {
            let isAcross = side == .left || side == .right
            let isAlong = side == .up || side == .down
            if isAcross && limit.x > 1 || isAlong && limit.y > 1
            {
                continue
            }
            let own = SIMD2(isAcross ? 1 : limit.x, isAlong ? 1 : limit.y)
            let n = 96
            let back = side.turn.transpose
            var low = SIMD2<Float>(repeating: 9)
            var high = SIMD2<Float>(repeating: -9)
            for y in 0...n
            {
                for x in 0...n
                {
                    let at = (SIMD2(Float(x), Float(y)) / Float(n) * 2 - 1) * own
                    if wide.sees(back * SIMD3(at, 1))
                    {
                        low = simd_min(low, at)
                        high = simd_max(high, at)
                    }
                }
            }
            guard high.x > low.x, high.y > low.y, (high.x - low.x) * (high.y - low.y) > 0.2 else
            {
                continue
            }
            let size = SIMD2<Int>(((high - low) * pixels / 2).rounded(.up)) &* 2
            result.append(Cut(side: side, width: size.x, height: size.y, focal: pixels, center: -low * pixels, largest: 0, fisheye: self))
        }
        let largest = result.map { max($0.width, $0.height) }.max() ?? 0
        for i in result.indices
        {
            result[i].largest = largest
        }
        return result
    }
}
