import simd

/// Finds where a photo was taken when it is known how the camera was turned.
struct TurnedPlacement
{
    private let camera: Camera
    /// The points, turned like the camera
    private let points: [SIMD3<Float>]
    private let positions: [SIMD2<Float>]
    private let rays: [SIMD3<Float>]

    init(_ camera: Camera, _ turn: simd_float3x3, _ points: [SIMD3<Float>], _ positions: [SIMD2<Float>])
    {
        var turned = camera
        let rows = turn.transpose
        turned.rotation = (rows[0], rows[1], rows[2])
        self.camera = turned
        self.points = points.map { turn * $0 }
        self.positions = positions
        rays = positions.map { simd_normalize(SIMD3(($0 - camera.center) / camera.focal, 1)) }
    }

    /// The camera that most points agree with, from random pairs of them. `limit` is in pixels.
    func find(within limit: Float) -> Camera?
    {
        var random = SeededRandom(state: 0)
        var best: [Int] = []
        for _ in 0..<300
        {
            let a = Int.random(in: points.indices, using: &random)
            let b = Int.random(in: points.indices, using: &random)
            guard a != b, let shift = shift([a, b]) else
            {
                continue
            }
            let found = inliers(shift, within: limit)
            if found.count > best.count
            {
                best = found
            }
        }
        guard best.count >= 12, let shift = shift(best) else
        {
            return nil
        }
        var result = camera
        result.translation = shift
        return result
    }

    /// The shift that puts the points on their rays, or nil if they don't tell
    private func shift(_ used: [Int]) -> SIMD3<Float>?
    {
        var m = simd_double3x3(0)
        var v = SIMD3<Double>.zero
        for i in used
        {
            let d = SIMD3<Double>(rays[i])
            let across = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
            m += across
            v -= across * SIMD3<Double>(points[i])
        }
        return abs(m.determinant) > 1e-7 * Double(used.count * used.count * used.count) ? SIMD3<Float>(m.inverse * v) : nil
    }

    private func inliers(_ shift: SIMD3<Float>, within limit: Float) -> [Int]
    {
        points.indices.filter { i in
            let p = points[i] + shift
            return p.z > 1e-6 && simd_distance(SIMD2(p.x, p.y) / p.z * camera.focal + camera.center, positions[i]) < limit
        }
    }
}
