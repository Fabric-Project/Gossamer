import Foundation
import simd

/// Scale, then rotation, then translation.
public struct Similarity: Sendable {
    public var scale: Float
    public var rotation: simd_quatf
    public var translation: SIMD3<Float>

    public init(scale: Float, rotation: simd_quatf, translation: SIMD3<Float>) {
        (self.scale, self.rotation, self.translation) = (scale, rotation, translation)
    }

    /// Least-squares fit that moves `from` onto `to` (Horn, 1987).
    init(moving from: [SIMD3<Float>], onto to: [SIMD3<Float>]) {
        let a = from.map(SIMD3<Double>.init), b = to.map(SIMD3<Double>.init), n = Double(a.count)
        let meanA = a.reduce(.zero, +) / n, meanB = b.reduce(.zero, +) / n
        var s = simd_double3x3(0), spreadA = 0.0, spreadB = 0.0 // s[column j of b][row i of a]
        for (p, q) in zip(a, b) {
            let x = p - meanA, y = q - meanB
            for j in 0..<3 { s[j] += x * y[j] }
            spreadA += simd_length_squared(x)
            spreadB += simd_length_squared(y)
        }
        func m(_ i: Int, _ j: Int) -> Double { s[j][i] }
        let rows: [SIMD4<Double>] = [
            [m(0, 0) + m(1, 1) + m(2, 2), m(1, 2) - m(2, 1), m(2, 0) - m(0, 2), m(0, 1) - m(1, 0)],
            [m(1, 2) - m(2, 1), m(0, 0) - m(1, 1) - m(2, 2), m(0, 1) + m(1, 0), m(2, 0) + m(0, 2)],
            [m(2, 0) - m(0, 2), m(0, 1) + m(1, 0), -m(0, 0) + m(1, 1) - m(2, 2), m(1, 2) + m(2, 1)],
            [m(0, 1) - m(1, 0), m(2, 0) + m(0, 2), m(1, 2) + m(2, 1), -m(0, 0) - m(1, 1) + m(2, 2)]]
        let q = Self.largestEigenvector(simd_double4x4(rows: rows)) // w, x, y, z
        let r = simd_quatd(ix: q.y, iy: q.z, iz: q.w, r: q.x).normalized
        let s0 = spreadA > 0 ? (spreadB / spreadA).squareRoot() : 1
        scale = Float(s0)
        rotation = simd_quatf(ix: Float(r.imag.x), iy: Float(r.imag.y), iz: Float(r.imag.z), r: Float(r.real))
        translation = SIMD3<Float>(meanB - s0 * r.act(meanA))
    }

    /// Jacobi rotations on a symmetric matrix.
    /// Moves cameras onto the same ones elsewhere. Turned as the cameras are, for places along a line don't tell. Nil if they all are in one place.
    init?(moving cameras: [(from: Camera, to: Camera)]) {
        var sum = SIMD4<Float>.zero
        for (from, to) in cameras {
            let turn = simd_quatf(simd_float3x3(to.matrix).transpose * simd_float3x3(from.matrix)).vector
            sum += simd_dot(turn, sum) < 0 ? -turn : turn
        }
        let n = Float(cameras.count), a = cameras.reduce(SIMD3<Float>.zero) { $0 + $1.from.position } / n, b = cameras.reduce(SIMD3<Float>.zero) { $0 + $1.to.position } / n
        let spread = cameras.reduce(SIMD2<Float>.zero) { $0 + SIMD2(simd_length_squared($1.from.position - a), simd_length_squared($1.to.position - b)) }
        guard spread.x > 0, spread.y > 0 else { return nil }
        let turn = simd_quatf(vector: simd_normalize(sum)), scale = (spread.y / spread.x).squareRoot()
        self.init(scale: scale, rotation: turn, translation: b - scale * turn.act(a))
    }

    static func largestEigenvector(_ matrix: simd_double4x4) -> SIMD4<Double> {
        var a = matrix, vectors = matrix_identity_double4x4
        for _ in 0..<50 {
            var off = 0.0
            for p in 0..<3 {
                for q in p + 1..<4 {
                    off += abs(a[q][p])
                    guard abs(a[q][p]) > 1e-300 else { continue }
                    let theta = (a[q][q] - a[p][p]) / (2 * a[q][p])
                    let t = (theta < 0 ? -1 : 1) / (abs(theta) + (theta * theta + 1).squareRoot()), c = 1 / (t * t + 1).squareRoot()
                    var j = matrix_identity_double4x4
                    (j[p][p], j[q][q], j[q][p], j[p][q]) = (c, c, t * c, -t * c)
                    a = j.transpose * a * j
                    vectors = vectors * j
                }
            }
            if off <= 1e-16 * (abs(a[0][0]) + abs(a[1][1]) + abs(a[2][2]) + abs(a[3][3])) { break }
        }
        return vectors[(0..<4).max { a[$0][$0] < a[$1][$1] }!]
    }

    public func applied(to point: SIMD3<Float>) -> SIMD3<Float> { scale * rotation.act(point) + translation }

    /// The camera that sees the moved world as the original one saw the world.
    public func applied(to camera: Camera) -> Camera {
        func turn(_ row: SIMD3<Float>) -> SIMD3<Float> { rotation.act(row) }
        let rows = (turn(camera.rotation.0), turn(camera.rotation.1), turn(camera.rotation.2)), center = applied(to: camera.position)
        return Camera(rotation: rows, translation: -SIMD3(simd_dot(rows.0, center), simd_dot(rows.1, center), simd_dot(rows.2, center)),
                      focal: camera.focal, center: camera.center, width: camera.width, height: camera.height)
    }
}

/// How far estimated cameras are from reference ones, once position, rotation and scale of the whole set are aligned.
public struct PoseComparison: Sendable, CustomStringConvertible {
    /// Moves the estimated cameras onto the reference.
    public let alignment: Similarity
    /// Degrees per camera.
    public let rotationErrors: [Float]
    /// Per camera, as a fraction of the reference cameras' largest distance from their mean.
    public let positionErrors: [Float]
    /// The usual summary for pose networks: over all pairs of cameras, the share whose relative rotation and direction of
    /// travel are both within a threshold, averaged over thresholds of 1 to 30 degrees.
    public let auc30: Float
    /// Median of estimated over reference focal length.
    public let focalRatio: Float

    public init(estimated: [Camera], reference: [Camera]) {
        precondition(estimated.count == reference.count && estimated.count > 1)
        alignment = Similarity(moving: estimated.map(\.position), onto: reference.map(\.position))
        let aligned = estimated.map(alignment.applied(to:))
        func matrix(_ c: Camera) -> simd_float3x3 { simd_float3x3(rows: [c.rotation.0, c.rotation.1, c.rotation.2]) }
        func degrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float { // Exact for small angles, unlike the arc cosine of the trace
            let d = simd_quatf(a * b.transpose)
            return 2 * atan2(simd_length(d.imag), abs(d.real)) * 180 / .pi
        }
        rotationErrors = zip(aligned, reference).map { degrees(matrix($0), matrix($1)) }
        let mean = reference.map(\.position).reduce(.zero, +) / Float(reference.count)
        let radius = reference.map { simd_distance($0.position, mean) }.max()!
        positionErrors = zip(aligned, reference).map { simd_distance($0.position, $1.position) / radius }

        var histogram = [Int](repeating: 0, count: 31), pairs = 0
        for i in estimated.indices {
            for j in estimated.indices where j > i {
                func relative(_ set: [Camera]) -> (simd_float3x3, SIMD3<Float>) {
                    let r = matrix(set[j]) * matrix(set[i]).transpose
                    return (r, set[j].translation - r * set[i].translation)
                }
                let (ra, ta) = relative(estimated), (rb, tb) = relative(reference)
                let travel = atan2(simd_length(simd_cross(ta, tb)), simd_dot(ta, tb)) * 180 / .pi
                histogram[min(Int(max(degrees(ra, rb), travel)), 30)] += 1
                pairs += 1
            }
        }
        var within = 0, sum = 0
        for bin in 0..<30 { within += histogram[bin]; sum += within }
        auc30 = Float(sum) / Float(30 * pairs)
        focalRatio = Self.median(zip(estimated, reference).map { $0.focal.x / $1.focal.x })
    }

    public static func median(_ values: [Float]) -> Float { values.sorted()[values.count / 2] }

    public var description: String {
        String(format: "AUC@30 %.3f, rotation median %.2f max %.2f deg, position median %.2f%% max %.2f%% of the radius, focal x%.3f", auc30,
               Self.median(rotationErrors), rotationErrors.max()!, Self.median(positionErrors) * 100, positionErrors.max()! * 100, focalRatio)
    }
}
