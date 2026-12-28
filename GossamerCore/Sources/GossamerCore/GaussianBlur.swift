import Foundation

/// 11x11 Gaussian with a standard deviation of 1.5, and zeros outside the image.
struct GaussianBlur
{
    private static let radius = 5

    private let width: Int
    private let height: Int
    private let weights: [Float]

    init(width: Int, height: Int)
    {
        self.width = width
        self.height = height
        let unscaledWeights = (-Self.radius...Self.radius).map { exp(-Float($0 * $0) / 4.5) }
        let sum = unscaledWeights.reduce(0, +)
        weights = unscaledWeights.map { $0 / sum }
    }

    func apply(to values: [Float]) -> [Float]
    {
        blurColumns(of: blurRows(of: values))
    }

    private func blurRows(of values: [Float]) -> [Float]
    {
        (0..<width * height).map { rowSum(around: $0, in: values) }
    }

    private func rowSum(around pixel: Int, in values: [Float]) -> Float
    {
        let column = pixel % width
        var sum: Float = 0
        for offset in max(-Self.radius, -column)...min(Self.radius, width - 1 - column)
        {
            sum += weights[offset + Self.radius] * values[pixel + offset]
        }
        return sum
    }

    /// Adds whole rows at a time, which is easier on the caches than going down each column.
    private func blurColumns(of values: [Float]) -> [Float]
    {
        var output = [Float](repeating: 0, count: values.count)
        for row in 0..<height
        {
            addRows(around: row, of: values, to: &output)
        }
        return output
    }

    private func addRows(around row: Int, of values: [Float], to output: inout [Float])
    {
        for offset in max(-Self.radius, -row)...min(Self.radius, height - 1 - row)
        {
            addRow(row + offset, of: values, weight: weights[offset + Self.radius], to: row, of: &output)
        }
    }

    private func addRow(_ sourceRow: Int, of values: [Float], weight: Float, to targetRow: Int, of output: inout [Float])
    {
        for column in 0..<width
        {
            output[targetRow * width + column] += weight * values[sourceRow * width + column]
        }
    }
}
