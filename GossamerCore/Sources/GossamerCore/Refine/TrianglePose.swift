import Foundation
import simd

/// Finds cameras from three points and the rays on which a photo shows them.
enum TrianglePose
{
    /// The up to 4 cameras that see three points along three rays (Grunert, 1841, as given by Haralick et al., 1994).
    static func cameras(_ p: [SIMD3<Double>], _ d: [SIMD3<Double>]) -> [CameraPose]
    {
        let a2 = simd_distance_squared(p[1], p[2])
        let b2 = simd_distance_squared(p[0], p[2])
        let c2 = simd_distance_squared(p[0], p[1])
        guard a2 > 0, b2 > 0, c2 > 0 else
        {
            return []
        }
        let ca = simd_dot(d[1], d[2])
        let cb = simd_dot(d[0], d[2])
        let cg = simd_dot(d[0], d[1])
        let q = (a2 - c2) / b2
        let sum = (a2 + c2) / b2
        let a = a2 / b2
        let c = c2 / b2
        let a4 = (q - 1) * (q - 1) - 4 * c * ca * ca
        let a3 = 4 * (q * (1 - q) * cb - (1 - sum) * ca * cg + 2 * c * ca * ca * cb)
        let a2a = q * q - 1 + 2 * q * q * cb * cb
        let a2b = 2 * (1 - c) * ca * ca - 4 * sum * ca * cb * cg + 2 * (1 - a) * cg * cg
        let a1 = 4 * (-q * (1 + q) * cb + 2 * a * cg * cg * cb - (1 - sum) * ca * cg)
        let a0 = (1 + q) * (1 + q) - 4 * a * cg * cg
        return positiveRoots([a0, a1, 2 * (a2a + a2b), a3, a4]).compactMap { v in
            let below = 2 * (cg - v * ca)
            guard abs(below) > 1e-9 else
            {
                return nil
            }
            let u = ((q - 1) * v * v - 2 * q * cb * v + 1 + q) / below
            let s = 1 + v * v - 2 * v * cb
            guard u > 0, s > 0 else
            {
                return nil
            }
            let first = (b2 / s).squareRoot()
            let seen = [first * d[0], u * first * d[1], v * first * d[2]]
            guard let from = frame(p), let to = frame(seen) else
            {
                return nil
            }
            let r = to * from.transpose
            return CameraPose(rotation: r, translation: seen[0] - r * p[0])
        }
    }

    /// Axes fixed to a triangle.
    private static func frame(_ p: [SIMD3<Double>]) -> simd_double3x3?
    {
        let x = p[1] - p[0]
        let z = simd_cross(x, p[2] - p[0])
        guard simd_length(x) > 1e-12, simd_length(z) > 1e-12 else
        {
            return nil
        }
        let x1 = simd_normalize(x)
        let z1 = simd_normalize(z)
        return simd_double3x3(columns: (x1, simd_cross(z1, x1), z1))
    }

    /// Roots above 0 of a polynomial, lowest coefficient first: between neighboring extrema there is at most one.
    private static func positiveRoots(_ c: [Double]) -> [Double]
    {
        guard c.count > 1 else
        {
            return []
        }
        func value(_ x: Double) -> Double
        {
            c.reversed().reduce(0) { $0 * x + $1 }
        }
        let slope = c.indices.dropFirst().map { Double($0) * c[$0] }
        let edges = [0] + positiveRoots(slope) + [1000]
        return zip(edges, edges.dropFirst()).compactMap { from, to in
            var (low, high) = (from, to)
            var sign = value(low)
            guard sign * value(high) < 0 else
            {
                return nil
            }
            for _ in 0..<60
            {
                let middle = (low + high) / 2
                let v = value(middle)
                if v * sign > 0
                {
                    low = middle
                    sign = v
                }
                else
                {
                    high = middle
                }
            }
            return (low + high) / 2
        }
    }
}
