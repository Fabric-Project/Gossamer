import simd

/// The equations for one point alone
struct PointBlock
{
    let inverse: simd_double3x3
    let gradient: SIMD3<Double>

    /// Nil if the observations don't hold the point.
    init?(_ sums: PointSums, damping: Double)
    {
        guard sums.count >= 2 else
        {
            return nil
        }
        var matrix = sums.matrix
        for k in 0..<3
        {
            matrix[k][k] += damping * matrix[k][k] + 1e-12
        }
        let inverse = matrix.inverse
        guard inverse[0][0].isFinite else
        {
            return nil
        }
        self.inverse = inverse
        gradient = sums.gradient
    }
}
