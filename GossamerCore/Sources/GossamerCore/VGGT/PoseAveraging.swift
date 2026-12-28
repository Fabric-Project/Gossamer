import Foundation
import GossamerTracking
import simd

/// Finds the cameras that agree best with guesses of how each lies relative to each other one, as in VGGT-mu.
///
/// First the rotations, by coordinate descent (Olsson et al., 2025), then the positions, by least squares. Both weigh each guess by how
/// certain the network is about it in each direction.
enum PoseAveraging
{
    /// Numbers per pair: translation, quaternion (x, y, z, w), the lower half of a 6 x 6 matrix, and the confidence.
    static let numbers = 3 + 4 + 21 + 1
    /// Confidence above which a pair counts, before the sigmoid. 0.9 after it.
    private static let threshold = log(0.9 / 0.1)

    /// `relative` has [count, count, numbers]: where camera j is as seen from camera i. The first camera becomes the origin.
    static func solve(count n: Int, _ relative: [Float]) -> [Pose]
    {
        precondition(relative.count == n * n * numbers)
        guard n > 1 else
        {
            return [Pose](repeating: Pose(rotation: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero), count: n)
        }
        let pairs = usable(n, relative).map { pair($0.x, $0.y, relative, n) }
        var rotations = turn(n, pairs)
        let first = rotations[0].transpose
        for i in 0..<n
        {
            rotations[i] *= first
        }
        return zip(rotations, move(n, pairs, rotations)).map { Pose(rotation: simd_quatd($0).normalized, translation: $1) }
    }

    /// Pairs that the network is confident about, and the best others where those leave the cameras in separate groups.
    private static func usable(_ n: Int, _ relative: [Float]) -> [SIMD2<Int>]
    {
        func confidence(_ i: Int, _ j: Int) -> Double
        {
            Double(relative[(i * n + j) * numbers + numbers - 1])
        }
        var parent = Array(0..<n)
        var pairs: [SIMD2<Int>] = []
        var doubtful: [SIMD2<Int>] = []
        func root(_ i: Int) -> Int
        {
            var i = i
            while parent[i] != i
            {
                parent[i] = parent[parent[i]]
                i = parent[i]
            }
            return i
        }
        // Like the original, only the direction from the lower to the higher number decides what is connected.
        for i in 0..<n
        {
            for j in 0..<n where i != j
            {
                if confidence(i, j) > threshold
                {
                    pairs.append([i, j])
                    if i < j
                    {
                        parent[root(j)] = root(i)
                    }
                }
                else if i < j
                {
                    doubtful.append([i, j])
                }
            }
        }
        for p in doubtful.sorted(by: { confidence($0.x, $0.y) > confidence($1.x, $1.y) }) where root(p.x) != root(p.y)
        {
            parent[root(p.y)] = root(p.x)
            pairs.append(p)
            if confidence(p.y, p.x) <= threshold
            {
                pairs.append([p.y, p.x])
            }
        }
        return pairs
    }

    private static func pair(_ i: Int, _ j: Int, _ relative: [Float], _ n: Int) -> Pair
    {
        let start = (i * n + j) * numbers
        func value(_ k: Int) -> Double
        {
            Double(relative[start + k])
        }
        let r = simd_double3x3(simd_quatd(ix: value(3), iy: value(4), iz: value(5), r: value(6)).normalized)
        // The matrix is L times its transpose. Its first three rows are about the translation, the others about the rotation.
        var top = simd_double3x3(0)
        var left = simd_double3x3(0)
        var bottom = simd_double3x3(0)
        var k = 7
        for row in 0..<6
        {
            for column in 0...row
            {
                let v = row == column ? log1p(exp(-abs(value(k)))) + max(value(k), 0) + 1e-6 : value(k)
                if row < 3
                {
                    top[column][row] = v
                }
                else if column < 3
                {
                    left[column][row - 3] = v
                }
                else
                {
                    bottom[column - 3][row - 3] = v
                }
                k += 1
            }
        }
        // What is left about the rotation when the translation is unknown: the terms with `left` cancel.
        return Pair(
            i: i, j: j, rotation: r, translation: [value(0), value(1), value(2)],
            turnCertainty: r * (bottom * bottom.transpose) * r.transpose, moveCertainty: r * (top * top.transpose) * r.transpose)
    }

    /// Rotations R that make the sum of R_j^T W_ij R_i largest, one camera at a time while the others stay.
    private static func turn(_ n: Int, _ pairs: [Pair]) -> [simd_double3x3]
    {
        let forward = pairs.filter { $0.i < $0.j }
        // Per camera, its partners and the matrix by which a partner's rotation counts.
        var partners = [[(other: Int, weight: simd_double3x3)]](repeating: [], count: n)
        for p in forward
        {
            let trace = p.turnCertainty[0][0] + p.turnCertainty[1][1] + p.turnCertainty[2][2]
            let cost =
                (simd_double3x3(diagonal: SIMD3(repeating: trace / 2)) - p.turnCertainty) * p.rotation * (0.5 / Double(forward.count))
            partners[p.i].append((p.j, cost.transpose))
            partners[p.j].append((p.i, cost))
        }
        var rotations = [simd_double3x3](repeating: simd_double3x3(0), count: n)
        var before = 0.0
        func pull(_ k: Int) -> simd_double3x3
        {
            partners[k].reduce(into: simd_double3x3(0)) { $0 += $1.weight * rotations[$1.other] }
        }
        var order = Array(0..<n)
        var random = SplitMix(state: 1)
        for _ in 0..<1000
        {
            order.shuffle(using: &random)
            for k in order where !partners[k].isEmpty
            {
                rotations[k] = nearest(pull(k))
            }
            let now = (0..<n).reduce(0.0) { sum, k in
                let m = pull(k)
                let r = rotations[k]
                return sum + simd_dot(m[0], r[0]) + simd_dot(m[1], r[1]) + simd_dot(m[2], r[2])
            }
            let change = abs(now - before)
            before = now
            if change < 1e-12
            {
                break
            }
        }
        return rotations
    }

    /// The rotation closest to a matrix (Horn, 1987).
    private static func nearest(_ matrix: simd_double3x3) -> simd_double3x3
    {
        let c0 = matrix[0]
        let c1 = matrix[1]
        let c2 = matrix[2]
        let xx: Double = c0.x
        let yy: Double = c1.y
        let zz: Double = c2.z
        let x: Double = c1.z - c2.y
        let y: Double = c2.x - c0.z
        let z: Double = c0.y - c1.x
        let xy: Double = c0.y + c1.x
        let xz: Double = c0.z + c2.x
        let yz: Double = c1.z + c2.y
        let trace: Double = xx + yy + zz
        let a: SIMD4<Double> = [trace, x, y, z]
        let b: SIMD4<Double> = [x, 2 * xx - trace, xy, xz]
        let c: SIMD4<Double> = [y, xy, 2 * yy - trace, yz]
        let d: SIMD4<Double> = [z, xz, yz, 2 * zz - trace]
        let v = Similarity.largestEigenvector(simd_double4x4(rows: [a, b, c, d]))
        return simd_double3x3(simd_quatd(ix: v.y, iy: v.z, iz: v.w, r: v.x).normalized)
    }

    /// Translations t that fit t_j = R_ij t_i + t_ij best, with the first at zero.
    private static func move(_ n: Int, _ pairs: [Pair], _ rotations: [simd_double3x3]) -> [SIMD3<Double>]
    {
        let size = 3 * (n - 1)
        var a = [Double](repeating: 0, count: size * size)
        var b = [Double](repeating: 0, count: size)
        for p in pairs
        {
            let r = rotations[p.j] * rotations[p.i].transpose
            let w = p.moveCertainty + simd_double3x3(diagonal: SIMD3(repeating: 1e-6))
            let sides = [(p.i, -1 * r), (p.j, matrix_identity_double3x3)]
            for (x, left) in sides where x > 0
            {
                let weighted = left.transpose * w
                let right = weighted * p.translation
                for k in 0..<3
                {
                    b[3 * (x - 1) + k] += right[k]
                }
                for (y, other) in sides where y > 0
                {
                    let block = weighted * other
                    for row in 0..<3
                    {
                        for column in 0..<3
                        {
                            a[(3 * (x - 1) + row) * size + 3 * (y - 1) + column] += block[column][row]
                        }
                    }
                }
            }
        }
        for k in 0..<size
        {
            a[k * size + k] += 1e-6
        }
        guard solveSymmetric(&a, &b, size) else
        {
            return [SIMD3<Double>](repeating: .zero, count: n)
        }
        return (0..<n).map { i in i == 0 ? .zero : SIMD3<Double>(b[3 * i - 3], b[3 * i - 2], b[3 * i - 1]) }
    }
}
