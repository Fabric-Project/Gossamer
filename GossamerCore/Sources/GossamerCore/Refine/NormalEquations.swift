import GossamerTracking

/// Least squares for a few unknowns, which `Refine` solves for thousands of times: adds up one measurement after another.
struct NormalEquations
{
    private let count: Int
    private var matrix: [Double]
    private var right: [Double]

    init(_ count: Int)
    {
        self.count = count
        matrix = [Double](repeating: 0, count: count * count)
        right = [Double](repeating: 0, count: count)
    }

    /// Adds a measurement that is off by `error`, and how that follows each unknown.
    mutating func add(_ derivatives: [Double], _ error: Double, weight: Double)
    {
        for row in 0..<count
        {
            right[row] -= weight * derivatives[row] * error
            for column in 0..<count
            {
                matrix[row * count + column] += weight * derivatives[row] * derivatives[column]
            }
        }
    }

    /// Holds an unknown where it is `offset` away from what is likely, by `spread` or so.
    mutating func hold(_ unknown: Int, spread: Double, offset: Double = 0)
    {
        matrix[unknown * (count + 1)] += 1 / (spread * spread)
        right[unknown] -= offset / (spread * spread)
    }

    /// Damps all unknowns a little.
    mutating func damp(_ share: Double)
    {
        for unknown in 0..<count
        {
            matrix[unknown * (count + 1)] *= 1 + share
        }
    }

    /// The change of the unknowns that fits best, or nil if the measurements don't tell.
    func solved() -> [Double]?
    {
        var matrix = matrix
        var solution = right
        return solveSymmetric(&matrix, &solution, count) ? solution : nil
    }
}
