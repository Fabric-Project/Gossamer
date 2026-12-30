import GossamerTracking

/// The same as `NormalEquations` for 6 unknowns, to the last bit, but without arrays: these are added up hundreds of millions of times.
struct SixEquations
{
    private static let count = 6

    /// One per unknown. The last 2 numbers of each stay 0.
    private var rows = (
        SIMD8<Double>.zero, SIMD8<Double>.zero, SIMD8<Double>.zero, SIMD8<Double>.zero, SIMD8<Double>.zero, SIMD8<Double>.zero
    )
    private var right = SIMD8<Double>.zero

    /// Adds a measurement that is off by `error`, and how that follows each unknown. The last 2 derivatives must be 0.
    @inline(__always)
    mutating func add(_ derivatives: SIMD8<Double>, _ error: Double, weight: Double)
    {
        let weighted = weight * derivatives
        right -= weighted * error
        rows.0 += weighted[0] * derivatives
        rows.1 += weighted[1] * derivatives
        rows.2 += weighted[2] * derivatives
        rows.3 += weighted[3] * derivatives
        rows.4 += weighted[4] * derivatives
        rows.5 += weighted[5] * derivatives
    }

    /// Holds an unknown where it is `offset` away from what is likely, by `spread` or so.
    mutating func hold(_ unknown: Int, spread: Double, offset: Double = 0)
    {
        changeDiagonal(unknown) { $0 + 1 / (spread * spread) }
        right[unknown] -= offset / (spread * spread)
    }

    /// Damps all unknowns a little.
    mutating func damp(_ share: Double)
    {
        for unknown in 0..<Self.count
        {
            changeDiagonal(unknown) { $0 * (1 + share) }
        }
    }

    /// The change of the unknowns that fits best, or nil if the measurements don't tell.
    func solved() -> SIMD8<Double>?
    {
        withUnsafeTemporaryAllocation(of: Double.self, capacity: Self.count * (Self.count + 1)) { numbers in
            let matrix = numbers.baseAddress!
            let solution = matrix + Self.count * Self.count
            for column in 0..<Self.count
            {
                matrix[column] = rows.0[column]
                matrix[Self.count + column] = rows.1[column]
                matrix[2 * Self.count + column] = rows.2[column]
                matrix[3 * Self.count + column] = rows.3[column]
                matrix[4 * Self.count + column] = rows.4[column]
                matrix[5 * Self.count + column] = rows.5[column]
                solution[column] = right[column]
            }
            guard solveSymmetric(matrix, solution, Self.count) else
            {
                return nil
            }
            return SIMD8(solution[0], solution[1], solution[2], solution[3], solution[4], solution[5], 0, 0)
        }
    }

    private mutating func changeDiagonal(_ unknown: Int, _ change: (Double) -> Double)
    {
        switch unknown
        {
        case 0: rows.0[0] = change(rows.0[0])
        case 1: rows.1[1] = change(rows.1[1])
        case 2: rows.2[2] = change(rows.2[2])
        case 3: rows.3[3] = change(rows.3[3])
        case 4: rows.4[4] = change(rows.4[4])
        default: rows.5[5] = change(rows.5[5])
        }
    }
}
