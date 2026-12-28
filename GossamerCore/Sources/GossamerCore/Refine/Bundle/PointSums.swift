import simd

/// What the observations of one point add to its own equations
struct PointSums
{
    private(set) var matrix = simd_double3x3(0)
    private(set) var gradient = SIMD3<Double>.zero
    private(set) var count = 0

    mutating func add(_ row: borrowing ObservationRow)
    {
        matrix += ObservationRow.outer(row.point, row.point)
        gradient += row.gradient(row.point)
        count += 1
    }
}
