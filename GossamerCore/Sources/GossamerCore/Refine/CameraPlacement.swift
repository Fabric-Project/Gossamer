import Foundation
import GossamerTracking
import simd

/// Finds the camera that sees known 3D points at given positions in a photo, when many of the pairs may be wrong.
enum CameraPlacement {
    /// `camera` provides the lens and image size. Nil if too few pairs agree on one camera.
    static func place(_ camera: Camera, points: [SIMD3<Float>], positions: [SIMD2<Float>], limit: Double = 8) -> (camera: Camera, inliers: [Int])? {
        let n = points.count
        guard n >= 12 else { return nil }
        let focal = SIMD2<Double>(camera.focal)
        let world = points.map { SIMD3<Double>($0) }, seen = positions.map { SIMD2<Double>($0 - camera.center) }
        let rays = seen.map { simd_normalize(SIMD3($0 / focal, 1)) }
        func error(_ r: simd_double3x3, _ t: SIMD3<Double>, _ i: Int) -> Double {
            let p = r * world[i] + t
            return p.z > 1e-9 ? simd_distance(focal * SIMD2(p.x, p.y) / p.z, seen[i]) : .infinity
        }

        // Cameras from random triples of points, until a better one is unlikely.
        var random = SeededRandom(state: 0)
        let sample = Array((0..<n).shuffled(using: &random).prefix(400)) // Enough to tell a good camera from a bad one
        var best = (count: 0, r: matrix_identity_double3x3, t: SIMD3<Double>.zero), tries = 1000, k = 0
        while k < tries {
            k += 1
            let a = Int.random(in: 0..<n, using: &random), b = Int.random(in: 0..<n, using: &random), c = Int.random(in: 0..<n, using: &random)
            guard a != b, b != c, a != c else { continue }
            for (r, t) in fromThree([world[a], world[b], world[c]], [rays[a], rays[b], rays[c]]) {
                var count = 0
                for i in sample where error(r, t, i) < limit { count += 1 }
                if count > best.count {
                    best = (count, r, t)
                    let share = Double(count) / Double(sample.count)
                    tries = min(1000, k + Int(5 / -log(max(1 - share * share * share, 1e-9))) + 10)
                }
            }
        }
        guard best.count >= 12 else { return nil }

        var start = camera
        let rows = best.r.transpose
        (start.rotation, start.translation) = ((SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2])), SIMD3(best.t))
        // Chance alone lets a few pairs agree, so ask for a fair number and a fair share.
        guard let found = settle(start, points, positions, within: Float(limit)), found.inliers.count >= 25, found.inliers.count * 5 > n else { return nil }
        return found
    }

    /// Moves a camera that is about right to where most points agree, and tells which those are.
    private static func settle(_ camera: Camera, _ points: [SIMD3<Float>], _ positions: [SIMD2<Float>], within widest: Float) -> (camera: Camera, inliers: [Int])? {
        let n = points.count, limit = Double(widest), focal = SIMD2<Double>(camera.focal)
        let world = points.map { SIMD3<Double>($0) }, seen = positions.map { SIMD2<Double>($0 - camera.center) }
        var r = camera.matrix, t = SIMD3<Double>(camera.translation)
        for scale in [limit / 2, limit / 4, 1, 1] {
            for _ in 0..<5 {
                var ata = [Double](repeating: 0, count: 36), atb = [Double](repeating: 0, count: 6), j = atb
                func add(_ turn: SIMD3<Double>, _ d: SIMD3<Double>, _ value: Double, _ weight: Double) {
                    for a in 0..<3 { (j[a], j[a + 3]) = (turn[a], d[a]) }
                    for a in 0..<6 {
                        atb[a] -= weight * j[a] * value
                        for b in 0..<6 { ata[a * 6 + b] += weight * j[a] * j[b] }
                    }
                }
                for i in 0..<n {
                    let p = r * world[i] + t
                    guard p.z > 1e-9 else { continue }
                    let u = SIMD2(p.x, p.y) / p.z, e = focal * u - seen[i], squared = simd_length_squared(e)
                    guard squared < 9 * limit * limit else { continue }
                    let weight = 1 / (1 + squared / (scale * scale))
                    let dx = SIMD3(focal.x, 0, -focal.x * u.x) / p.z, dy = SIMD3(0, focal.y, -focal.y * u.y) / p.z
                    add(simd_cross(p, dx), dx, e.x, weight)
                    add(simd_cross(p, dy), dy, e.y, weight)
                }
                for a in 0..<6 { ata[a * 7] *= 1 + 1e-9 }
                guard solveSymmetric(&ata, &atb, 6) else { return nil }
                let step = GossamerTracking.turn(SIMD3(atb[0], atb[1], atb[2]))
                (r, t) = (step * r, step * t + SIMD3(atb[3], atb[4], atb[5]))
            }
        }
        let inliers = (0..<n).filter { i in
            let p = r * world[i] + t
            return p.z > 1e-9 && simd_distance(focal * SIMD2(p.x, p.y) / p.z, seen[i]) < 4
        }
        var result = camera
        let rows = r.transpose
        (result.rotation, result.translation) = ((SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2])), SIMD3(t))
        return (result, inliers)
    }

    /// The same for a photo of which is known how it is turned, to a few degrees. Two points are enough to tell where it was taken, so fewer matches do.
    static func place(_ camera: Camera, turned turn: simd_float3x3, points: [SIMD3<Float>], positions: [SIMD2<Float>], limit: Float = 24) -> (camera: Camera, inliers: [Int])? {
        let n = points.count
        guard n >= 12 else { return nil }
        var camera = camera
        let rows = turn.transpose
        camera.rotation = (rows[0], rows[1], rows[2])
        let turned = points.map { turn * $0 }, rays = positions.map { simd_normalize(SIMD3(($0 - camera.center) / camera.focal, 1)) }
        /// The shift that puts the points on their rays, or nil if they don't tell
        func shift(_ used: [Int]) -> SIMD3<Float>? {
            var m = simd_double3x3(0), v = SIMD3<Double>.zero
            for i in used {
                let d = SIMD3<Double>(rays[i]), across = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
                m += across
                v -= across * SIMD3<Double>(turned[i])
            }
            return abs(m.determinant) > 1e-7 * Double(used.count * used.count * used.count) ? SIMD3<Float>(m.inverse * v) : nil
        }
        func inliers(_ t: SIMD3<Float>) -> [Int] {
            (0..<n).filter { i in
                let p = turned[i] + t
                return p.z > 1e-6 && simd_distance(SIMD2(p.x, p.y) / p.z * camera.focal + camera.center, positions[i]) < limit
            }
        }
        var random = SeededRandom(state: 0), best: [Int] = []
        for _ in 0..<300 {
            let a = Int.random(in: 0..<n, using: &random), b = Int.random(in: 0..<n, using: &random)
            guard a != b, let t = shift([a, b]) else { continue }
            let found = inliers(t)
            if found.count > best.count { best = found }
        }
        guard best.count >= 12, let t = shift(best) else { return nil }
        camera.translation = t
        guard let exact = settle(camera, points, positions, within: limit), TurnGuide.degrees(turn, simd_float3x3(exact.camera.matrix)) < 5 else { return nil }
        return exact.inliers.count >= 12 && exact.inliers.count * 5 > n ? exact : nil
    }

    /// The up to 4 cameras that see three points along three rays (Grunert, 1841, as given by Haralick et al., 1994).
    private static func fromThree(_ p: [SIMD3<Double>], _ d: [SIMD3<Double>]) -> [(simd_double3x3, SIMD3<Double>)] {
        let a2 = simd_distance_squared(p[1], p[2]), b2 = simd_distance_squared(p[0], p[2]), c2 = simd_distance_squared(p[0], p[1])
        guard a2 > 0, b2 > 0, c2 > 0 else { return [] }
        let ca = simd_dot(d[1], d[2]), cb = simd_dot(d[0], d[2]), cg = simd_dot(d[0], d[1])
        let q = (a2 - c2) / b2, sum = (a2 + c2) / b2, a = a2 / b2, c = c2 / b2
        let a4 = (q - 1) * (q - 1) - 4 * c * ca * ca
        let a3 = 4 * (q * (1 - q) * cb - (1 - sum) * ca * cg + 2 * c * ca * ca * cb)
        let a2a = q * q - 1 + 2 * q * q * cb * cb, a2b = 2 * (1 - c) * ca * ca - 4 * sum * ca * cb * cg + 2 * (1 - a) * cg * cg
        let a1 = 4 * (-q * (1 + q) * cb + 2 * a * cg * cg * cb - (1 - sum) * ca * cg)
        let a0 = (1 + q) * (1 + q) - 4 * a * cg * cg
        return positiveRoots([a0, a1, 2 * (a2a + a2b), a3, a4]).compactMap { v in
            let below = 2 * (cg - v * ca)
            guard abs(below) > 1e-9 else { return nil }
            let u = ((q - 1) * v * v - 2 * q * cb * v + 1 + q) / below, s = 1 + v * v - 2 * v * cb
            guard u > 0, s > 0 else { return nil }
            let first = (b2 / s).squareRoot()
            let seen = [first * d[0], u * first * d[1], v * first * d[2]]
            guard let from = frame(p), let to = frame(seen) else { return nil }
            let r = to * from.transpose
            return (r, seen[0] - r * p[0])
        }
    }

    /// Axes fixed to a triangle.
    private static func frame(_ p: [SIMD3<Double>]) -> simd_double3x3? {
        let x = p[1] - p[0], z = simd_cross(x, p[2] - p[0])
        guard simd_length(x) > 1e-12, simd_length(z) > 1e-12 else { return nil }
        let x1 = simd_normalize(x), z1 = simd_normalize(z)
        return simd_double3x3(columns: (x1, simd_cross(z1, x1), z1))
    }

    /// Roots above 0 of a polynomial, lowest coefficient first: between neighboring extrema there is at most one.
    private static func positiveRoots(_ c: [Double]) -> [Double] {
        guard c.count > 1 else { return [] }
        func value(_ x: Double) -> Double { c.reversed().reduce(0) { $0 * x + $1 } }
        let slope = c.indices.dropFirst().map { Double($0) * c[$0] }
        let edges = [0] + positiveRoots(slope) + [1000]
        return zip(edges, edges.dropFirst()).compactMap { from, to in
            var (low, high) = (from, to), sign = value(low)
            guard sign * value(high) < 0 else { return nil }
            for _ in 0..<60 {
                let middle = (low + high) / 2, v = value(middle)
                if v * sign > 0 { (low, sign) = (middle, v) } else { high = middle }
            }
            return (low + high) / 2
        }
    }
}
