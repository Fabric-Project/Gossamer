import Foundation
import simd

/// Keeps the matches between two photos that fit one relative camera motion.
///
/// The approximate cameras already say roughly on which line of the other photo a feature must lie. Correcting that motion
/// while the allowed distance to the line shrinks separates true matches from false ones.
enum PairGeometry {
    private static let distances: [Double] = [32, 16, 8, 4, 3]

    /// Indices of the matches to keep. Positions are in pixels.
    static func inliers(_ a: [SIMD2<Float>], _ b: [SIMD2<Float>], from: Camera, to: Camera) -> [Int] {
        guard a.count >= 12 else { return [] }
        let ra = from.matrix, rb = to.matrix
        var rotation = rb * ra.transpose
        var travel = SIMD3<Double>(to.translation) - rotation * SIMD3<Double>(from.translation)
        guard simd_length(travel) > 1e-9 else { return [] }
        travel = simd_normalize(travel)
        var zoom = 0.0 // Log of the correction to the focal length
        let fa = SIMD2<Double>(from.focal), fb = SIMD2<Double>(to.focal), pixels = (fa.x + fb.x) / 2
        let p = a.map { SIMD2<Double>($0 - from.center) / fa }, q = b.map { SIMD2<Double>($0 - to.center) / fb }

        /// Distance in pixels to the line where the match should be (Sampson's approximation).
        func error(_ e: simd_double3x3, _ s: Double, _ i: Int) -> Double {
            let x = SIMD3(p[i] * s, 1), y = SIMD3(q[i] * s, 1), l = e * x, m = e.transpose * y
            return simd_dot(y, l) / max(l.x * l.x + l.y * l.y + m.x * m.x + m.y * m.y, 1e-30).squareRoot() * pixels
        }
        func essential(_ r: simd_double3x3, _ t: SIMD3<Double>) -> simd_double3x3 {
            simd_double3x3(columns: (simd_cross(t, r[0]), simd_cross(t, r[1]), simd_cross(t, r[2])))
        }
        for distance in distances {
            for _ in 0..<4 {
                let side = simd_normalize(simd_cross(travel, abs(travel.x) < 0.8 ? [1, 0, 0] : [0, 1, 0])), up = simd_cross(travel, side)
                func moved(_ d: [Double]) -> (simd_double3x3, SIMD3<Double>, Double) {
                    (turn(SIMD3(d[0], d[1], d[2])) * rotation, simd_normalize(travel + d[3] * side + d[4] * up), zoom + d[5])
                }
                let h = 1e-6, now = essential(rotation, travel), scale = exp(-zoom)
                let nudged = (0..<6).map { k -> (simd_double3x3, Double) in
                    var d = [Double](repeating: 0, count: 6)
                    d[k] = h
                    let (r, t, z) = moved(d)
                    return (essential(r, t), exp(-z))
                }
                var ata = [Double](repeating: 0, count: 36), atb = [Double](repeating: 0, count: 6), j = [Double](repeating: 0, count: 6)
                for i in p.indices {
                    let r = error(now, scale, i)
                    guard abs(r) < 2 * distance else { continue }
                    let weight = 1 / (1 + r * r / (distance * distance / 4))
                    for k in 0..<6 { j[k] = (error(nudged[k].0, nudged[k].1, i) - r) / h }
                    for k in 0..<6 {
                        atb[k] -= weight * j[k] * r
                        for l in 0..<6 { ata[k * 6 + l] += weight * j[k] * j[l] }
                    }
                }
                // The start is off by a few degrees at most, and the focal length by a few percent.
                let doubt = [0.05, 0.05, 0.05, 0.3, 0.3, 0.03]
                for k in 0..<6 { ata[k * 7] += 1 / (doubt[k] * doubt[k]) }
                atb[5] -= zoom / (doubt[5] * doubt[5])
                guard solveSymmetric(&ata, &atb, 6) else { return [] }
                (rotation, travel, zoom) = moved(atb)
            }
        }
        let e = essential(rotation, travel), s = exp(-zoom), last = distances.last!
        let kept = p.indices.filter { abs(error(e, s, $0)) < last }
        return kept.count >= 15 && kept.count * 4 > p.count ? kept : []
    }
}

/// Rotation by the vector's length around its direction.
func turn(_ v: SIMD3<Double>) -> simd_double3x3 {
    let angle = simd_length(v)
    return angle > 1e-300 ? simd_double3x3(simd_quatd(angle: angle, axis: v / angle)) : matrix_identity_double3x3
}

extension Camera {
    var matrix: simd_double3x3 { simd_double3x3(rows: [SIMD3(rotation.0), SIMD3(rotation.1), SIMD3(rotation.2)]) }
}
