import Foundation
import simd

/// Scale, then rotation, then translation.
public struct Similarity: Sendable
{
    public var scale: Float
    public var rotation: simd_quatf
    public var translation: SIMD3<Float>

    public init(scale: Float, rotation: simd_quatf, translation: SIMD3<Float>)
    {
        self.scale = scale
        self.rotation = rotation
        self.translation = translation
    }

    /// Least-squares fit that moves `from` onto `to` (Horn, 1987).
    init(moving from: [SIMD3<Float>], onto to: [SIMD3<Float>])
    {
        let a = from.map(SIMD3<Double>.init)
        let b = to.map(SIMD3<Double>.init)
        let n = Double(a.count)
        let meanA = a.reduce(.zero, +) / n
        let meanB = b.reduce(.zero, +) / n
        var s = simd_double3x3(0)
        var spreadA = 0.0
        var spreadB = 0.0 // s[column j of b][row i of a]
        for (p, q) in zip(a, b)
        {
            let x = p - meanA
            let y = q - meanB
            for j in 0..<3
            {
                s[j] += x * y[j]
            }
            spreadA += simd_length_squared(x)
            spreadB += simd_length_squared(y)
        }
        func m(_ i: Int, _ j: Int) -> Double
        {
            s[j][i]
        }
        let rows: [SIMD4<Double>] = [
            [m(0, 0) + m(1, 1) + m(2, 2), m(1, 2) - m(2, 1), m(2, 0) - m(0, 2), m(0, 1) - m(1, 0)],
            [m(1, 2) - m(2, 1), m(0, 0) - m(1, 1) - m(2, 2), m(0, 1) + m(1, 0), m(2, 0) + m(0, 2)],
            [m(2, 0) - m(0, 2), m(0, 1) + m(1, 0), -m(0, 0) + m(1, 1) - m(2, 2), m(1, 2) + m(2, 1)],
            [m(0, 1) - m(1, 0), m(2, 0) + m(0, 2), m(1, 2) + m(2, 1), -m(0, 0) - m(1, 1) + m(2, 2)]
        ]
        let q = Self.largestEigenvector(simd_double4x4(rows: rows)) // w, x, y, z
        let r = simd_quatd(ix: q.y, iy: q.z, iz: q.w, r: q.x).normalized
        let s0 = spreadA > 0 ? (spreadB / spreadA).squareRoot() : 1
        scale = Float(s0)
        rotation = simd_quatf(ix: Float(r.imag.x), iy: Float(r.imag.y), iz: Float(r.imag.z), r: Float(r.real))
        translation = SIMD3<Float>(meanB - s0 * r.act(meanA))
    }

    /// Jacobi rotations on a symmetric matrix.
    /// Moves cameras onto the same ones elsewhere. Turned as the cameras are, for places along a line don't tell. Nil if they all are in one place.
    init?(moving cameras: [(from: Camera, to: Camera)])
    {
        var sum = SIMD4<Float>.zero
        for (from, to) in cameras
        {
            let turn = simd_quatf(simd_float3x3(to.matrix).transpose * simd_float3x3(from.matrix)).vector
            sum += simd_dot(turn, sum) < 0 ? -turn : turn
        }
        let n = Float(cameras.count)
        let a = cameras.reduce(SIMD3<Float>.zero) { $0 + $1.from.position } / n
        let b = cameras.reduce(SIMD3<Float>.zero) { $0 + $1.to.position } / n
        let spread = cameras.reduce(SIMD2<Float>.zero) {
            $0 + SIMD2(simd_length_squared($1.from.position - a), simd_length_squared($1.to.position - b))
        }
        guard spread.x > 0, spread.y > 0 else
        {
            return nil
        }
        let turn = simd_quatf(vector: simd_normalize(sum))
        let scale = (spread.y / spread.x).squareRoot()
        self.init(scale: scale, rotation: turn, translation: b - scale * turn.act(a))
    }

    static func largestEigenvector(_ matrix: simd_double4x4) -> SIMD4<Double>
    {
        var a = matrix
        var vectors = matrix_identity_double4x4
        for _ in 0..<50
        {
            var off = 0.0
            for p in 0..<3
            {
                for q in p + 1..<4
                {
                    off += abs(a[q][p])
                    guard abs(a[q][p]) > 1e-300 else
                    {
                        continue
                    }
                    let theta = (a[q][q] - a[p][p]) / (2 * a[q][p])
                    let t = (theta < 0 ? -1 : 1) / (abs(theta) + (theta * theta + 1).squareRoot())
                    let c = 1 / (t * t + 1).squareRoot()
                    var j = matrix_identity_double4x4
                    j[p][p] = c
                    j[q][q] = c
                    j[q][p] = t * c
                    j[p][q] = -t * c
                    a = j.transpose * a * j
                    vectors = vectors * j
                }
            }
            if off <= 1e-16 * (abs(a[0][0]) + abs(a[1][1]) + abs(a[2][2]) + abs(a[3][3]))
            {
                break
            }
        }
        return vectors[(0..<4).max { a[$0][$0] < a[$1][$1] }!]
    }

    public func applied(to point: SIMD3<Float>) -> SIMD3<Float>
    {
        scale * rotation.act(point) + translation
    }

    /// The camera that sees the moved world as the original one saw the world.
    public func applied(to camera: Camera) -> Camera
    {
        func turn(_ row: SIMD3<Float>) -> SIMD3<Float>
        {
            rotation.act(row)
        }
        let rows = (turn(camera.rotation.0), turn(camera.rotation.1), turn(camera.rotation.2))
        let center = applied(to: camera.position)
        return Camera(
            rotation: rows, translation: -SIMD3(simd_dot(rows.0, center), simd_dot(rows.1, center), simd_dot(rows.2, center)),
            focal: camera.focal, center: camera.center, width: camera.width, height: camera.height)
    }
}
