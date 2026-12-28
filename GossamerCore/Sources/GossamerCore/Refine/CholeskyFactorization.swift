import Accelerate
import Dispatch

/// Turns the lower half of a symmetric matrix into its Cholesky factor, one block of columns after another.
struct CholeskyFactorization
{
    private static let blockSize = 64

    private let matrix: UnsafeMutablePointer<Double>
    /// Rows and columns
    private let count: Int
    /// Reused by all blocks
    private var product: [Double] = []

    init(_ matrix: UnsafeMutablePointer<Double>, _ count: Int)
    {
        self.matrix = matrix
        self.count = count
    }

    /// False if the matrix is not positive definite.
    mutating func run() -> Bool
    {
        for start in stride(from: 0, to: count, by: Self.blockSize)
        {
            let block = start..<min(start + Self.blockSize, count)
            guard factorDiagonal(block) else
            {
                return false
            }
            if block.upperBound < count
            {
                solveBelow(block)
                updateRest(block)
            }
        }
        return true
    }

    /// `value` minus the products of what two rows have in the columns of the block before `column`.
    private static func reduced(_ value: Double, _ row: UnsafePointer<Double>, _ other: UnsafePointer<Double>, _ columns: Range<Int>)
        -> Double
    {
        var value = value
        for k in columns
        {
            value -= row[k] * other[k]
        }
        return value
    }

    private func factorDiagonal(_ block: Range<Int>) -> Bool
    {
        for j in block
        {
            let row = matrix + j * count
            let square = Self.reduced(row[j], row, row, block.lowerBound..<j)
            guard square > 0, square.isFinite else
            {
                return false
            }
            let root = square.squareRoot()
            row[j] = root
            for i in j + 1..<max(block.upperBound, j + 1)
            {
                let lower = matrix + i * count
                lower[j] = Self.reduced(lower[j], lower, row, block.lowerBound..<j) / root
            }
        }
        return true
    }

    /// L21 = A21 L11^-T
    private func solveBelow(_ block: Range<Int>)
    {
        let end = block.upperBound
        let rest = count - end
        let bands = max(1, min(rest / 32, 16))
        nonisolated(unsafe) let matrix = matrix
        let count = count
        DispatchQueue.concurrentPerform(iterations: bands) { band in
            for i in end + rest * band / bands..<end + rest * (band + 1) / bands
            {
                let row = matrix + i * count
                for j in block
                {
                    let diagonal = matrix + j * count
                    row[j] = Self.reduced(row[j], row, diagonal, block.lowerBound..<j) / diagonal[j]
                }
            }
        }
    }

    /// A22 -= L21 L21^T
    private mutating func updateRest(_ block: Range<Int>)
    {
        let end = block.upperBound
        let rest = count - end
        var panel: [Double] = []
        panel.reserveCapacity(rest * block.count)
        for i in end..<count
        {
            panel += UnsafeBufferPointer(start: matrix + i * count + block.lowerBound, count: block.count)
        }
        var turned = [Double](repeating: 0, count: rest * block.count)
        vDSP_mtransD(panel, 1, &turned, 1, vDSP_Length(block.count), vDSP_Length(rest))
        if product.count < rest * rest
        {
            product = [Double](repeating: 0, count: rest * rest)
        }
        vDSP_mmulD(panel, 1, turned, 1, &product, 1, vDSP_Length(rest), vDSP_Length(rest), vDSP_Length(block.count))
        product.withUnsafeBufferPointer { product in
            for i in 0..<rest
            {
                let row = matrix + (end + i) * count + end
                vDSP_vsubD(product.baseAddress! + i * rest, 1, row, 1, row, 1, vDSP_Length(i + 1))
            }
        }
    }
}
