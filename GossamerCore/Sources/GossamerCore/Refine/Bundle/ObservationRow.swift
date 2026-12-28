import simd

/// How far one detail is from where its point projects, and how that follows the unknowns. Everything is already weighted.
struct ObservationRow
{
    /// Rows for x and y
    typealias Pair = (SIMD3<Double>, SIMD3<Double>)

    var turn: Pair = (.zero, .zero)
    var shift: Pair = (.zero, .zero)
    var point: Pair = (.zero, .zero)
    var center: Pair = (.zero, .zero)
    var lens: (BundleAdjuster.LensValues, BundleAdjuster.LensValues) = (.zero, .zero)
    var error: SIMD2<Double> = .zero

    /// `a` transposed times `b`, column by column
    static func outer(_ a: Pair, _ b: Pair) -> simd_double3x3
    {
        simd_double3x3(columns: (a.0 * b.0.x + a.1 * b.1.x, a.0 * b.0.y + a.1 * b.1.y, a.0 * b.0.z + a.1 * b.1.z))
    }

    /// `pair` transposed times the error
    func gradient(_ pair: Pair) -> SIMD3<Double>
    {
        pair.0 * error.x + pair.1 * error.y
    }
}
