/// Sums over a share of the points: the matrix and the right side of the equations for poses and lenses. Rows and columns are
/// those of `BundleAdjuster.size` per pose (turn, shift, and center if solved for), then 4 per lens. Reused by all iterations,
/// because getting this much fresh memory each time takes as long as filling it.
final class NormalSums: @unchecked Sendable
{
    var matrix: [Double]
    var right: [Double]

    init(_ count: Int)
    {
        matrix = [Double](repeating: 0, count: count * count)
        right = [Double](repeating: 0, count: count)
    }

    func clear()
    {
        matrix.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
        right.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
    }
}
