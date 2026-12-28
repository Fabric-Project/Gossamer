import Accelerate
import simd

/// Sums over a share of the points: the matrix and the right side of the equations for poses and lenses. Unknowns are those of all poses, `size` each (turn,
/// shift, and center if solved for), and then 4 per lens.
///
/// What two poses share sits together in memory. In a plain matrix it would be spread over 8 distant rows, and fetching those took most of the solver's time.
/// Reused by all iterations, because getting this much fresh memory each time takes as long as filling it.
final class NormalSums: @unchecked Sendable
{
    let poseCount: Int
    let size: Int
    let lensUnknowns: Int
    /// 8 x 8 numbers for each pose with itself and those before it
    var pairs: [Double]
    /// All unknowns, times those of the lenses
    var lenses: [Double]
    var right: [Double]

    var poseUnknowns: Int { poseCount * size }
    var count: Int { poseUnknowns + lensUnknowns }

    init(poses: Int, size: Int, lenses: Int)
    {
        poseCount = poses
        self.size = size
        lensUnknowns = lenses * 4
        let count = poses * size + lenses * 4
        pairs = [Double](repeating: 0, count: poses * (poses + 1) / 2 * 64)
        self.lenses = [Double](repeating: 0, count: count * lenses * 4)
        right = [Double](repeating: 0, count: count)
    }

    /// Where the block of two poses begins, of which `other` must not come after `pose`
    static func pair(_ pose: Int, _ other: Int) -> Int
    {
        (pose * (pose + 1) / 2 + other) * 64
    }

    func clear()
    {
        pairs.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
        lenses.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
        right.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
    }

    /// The lower half of the whole matrix, row by row
    func matrix() -> [Double]
    {
        let count = count
        return [Double](unsafeUninitializedCapacity: count * count) { matrix, filled in
            matrix.initialize(repeating: 0)
            for pose in 0..<poseCount
            {
                copyPose(pose, to: matrix.baseAddress!)
            }
            for row in 0..<count
            {
                for lens in max(row - poseUnknowns, 0)..<lensUnknowns
                {
                    matrix[(poseUnknowns + lens) * count + row] = lenses[row * lensUnknowns + lens]
                }
            }
            filled = count * count
        }
    }

    private func copyPose(_ pose: Int, to matrix: UnsafeMutablePointer<Double>)
    {
        for other in 0...pose
        {
            let start = Self.pair(pose, other)
            for k in 0..<size
            {
                for m in 0..<size
                {
                    matrix[(pose * size + k) * count + other * size + m] = pairs[start + k * 8 + m]
                }
            }
        }
    }
}
