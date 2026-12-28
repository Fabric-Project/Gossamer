import Foundation

extension ColorMatch
{
    /// Least squares equations for the logarithms of the photos' gains. Only the lower half of the matrix is filled.
    struct Equations: Sendable
    {
        private let count: Int
        var matrix: [Double]
        var vector: [Double]

        init(count: Int)
        {
            self.count = count
            matrix = [Double](repeating: 0, count: count * count)
            vector = [Double](repeating: 0, count: count)
        }

        /// Adds some of the details, at the current gains. Those that differ from the detail's median by more than `scale` count less.
        mutating func add(_ details: Details, _ range: Range<Int>, _ logs: [Double], scale: Double)
        {
            var values: [Double] = []
            var weights: [Double] = []
            // Threads that count references to the same arrays would hold each other up.
            details.samples.withUnsafeBufferPointer { samples in
                for detail in range
                {
                    let own = UnsafeBufferPointer(rebasing: samples[details.range(ofDetail: detail)])
                    values.removeAll(keepingCapacity: true)
                    for sample in own
                    {
                        values.append(sample.value + logs[sample.photo])
                    }
                    Self.weigh(&values, &weights, scale)
                    add(own, weights)
                }
            }
        }

        private static func weigh(_ values: inout [Double], _ weights: inout [Double], _ scale: Double)
        {
            weights.removeAll(keepingCapacity: true)
            weights.append(contentsOf: values)
            values.sort()
            let middle = values[values.count / 2]
            for index in weights.indices
            {
                let difference = (weights[index] - middle) / scale
                weights[index] = 1 / (1 + difference * difference)
            }
        }

        private mutating func add(_ samples: UnsafeBufferPointer<Sample>, _ weights: [Double])
        {
            var total = 0.0
            var sum = 0.0
            for (sample, weight) in zip(samples, weights)
            {
                total += weight
                sum += weight * sample.value
            }
            let mean = sum / total
            for (sample, weight) in zip(samples, weights)
            {
                let row = sample.photo * count
                let share = weight / total
                vector[sample.photo] += weight * (mean - sample.value)
                matrix[row + sample.photo] += weight
                for (other, otherWeight) in zip(samples, weights) where other.photo <= sample.photo
                {
                    matrix[row + other.photo] -= share * otherWeight
                }
            }
        }
    }
}
