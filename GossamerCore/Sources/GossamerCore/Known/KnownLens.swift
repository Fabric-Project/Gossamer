import Foundation
import simd

/// A lens as COLMAP describes it, with all that OpenCV's model knows
struct KnownLens: Hashable, Sendable
{
    /// Pixels that the simpler lens may be off by at most
    static let largestError = 0.5
    private static let steps = 24

    var width, height: Int
    var focal, center: SIMD2<Double>
    /// k1 to k6, of which the last three divide
    var radial = [Double](repeating: 0, count: 6)
    /// p1 and p2: a lens that sits crooked
    var tangential = SIMD2<Double>.zero

    /// Where the lens shows what lies in direction (x, y, 1).
    func project(_ ray: SIMD2<Double>) -> SIMD2<Double>
    {
        let r2 = simd_length_squared(ray)
        let above = 1 + r2 * (radial[0] + r2 * (radial[1] + r2 * radial[2]))
        let below = 1 + r2 * (radial[3] + r2 * (radial[4] + r2 * radial[5]))
        let (p, q) = (tangential.x, tangential.y)
        let across = 2 * ray.x * ray.y
        let shift = SIMD2(p * across + q * (r2 + 2 * ray.x * ray.x), p * (r2 + 2 * ray.y * ray.y) + q * across)
        return (ray * above / below + shift) * focal + center
    }

    /// The lens that Gossamer trains with, and how many pixels that is off at most: it only knows k1 and k2, so the rest is spread over all
    /// that it does know.
    func simplified() -> (focal: SIMD2<Double>, center: SIMD2<Double>, distortion: Distortion, error: Double)
    {
        guard tangential != .zero || radial[2...].contains(where: { $0 != 0 }) else
        {
            return (focal, center, Distortion(k1: Float(radial[0]), k2: Float(radial[1])), 0)
        }
        let rays = rays()
        let stretch = focal.y / focal.x
        // Linear in focal, focal k1, focal k2 and both centers
        var equations = NormalEquations(5)
        for ray in rays
        {
            let seen = project(ray)
            let r2 = simd_length_squared(ray)
            equations.add([ray.x, ray.x * r2, ray.x * r2 * r2, 1, 0], -seen.x, weight: 1)
            equations.add([ray.y, ray.y * r2, ray.y * r2 * r2, 0, 1], -seen.y / stretch, weight: 1)
        }
        guard let found = equations.solved() else
        {
            return (focal, center, Distortion(), .infinity)
        }
        var simple = KnownLens(
            width: width, height: height, focal: SIMD2(found[0], found[0] * stretch), center: SIMD2(found[3], found[4] * stretch))
        simple.radial[0] = found[1] / found[0]
        simple.radial[1] = found[2] / found[0]
        let error = rays.map { simd_distance(simple.project($0), project($0)) }.max() ?? 0
        return (simple.focal, simple.center, Distortion(k1: Float(simple.radial[0]), k2: Float(simple.radial[1])), error)
    }

    /// Directions that reach all parts of the photo
    private func rays() -> [SIMD2<Double>]
    {
        let size = SIMD2(Double(width), Double(height))
        return (0...Self.steps).flatMap { row in
            (0...Self.steps).map { column in
                undone(SIMD2(Double(column), Double(row)) / Double(Self.steps) * size)
            }
        }
    }

    /// The direction of what the photo shows at `pixel`
    private func undone(_ pixel: SIMD2<Double>) -> SIMD2<Double>
    {
        let bent = (pixel - center) / focal
        var ray = bent
        for _ in 0..<30
        {
            ray += bent - (project(ray) - center) / focal
        }
        return ray
    }
}
