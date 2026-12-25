import Foundation

/// Bicubic resampling as Pillow and PyTorch's antialiased mode do it: a = -0.5, and the kernel widens when shrinking.
struct BicubicFilter {
    var taps: [(first: Int, weights: [Float])]

    init(from input: Int, to output: Int) {
        let scale = Double(input) / Double(output), stretch = max(scale, 1), support = 2 * stretch
        taps = (0..<output).map { i in
            let center = (Double(i) + 0.5) * scale
            let first = max(0, Int(center - support + 0.5)), end = min(input, Int(center + support + 0.5))
            let weights = (first..<end).map { Self.kernel((Double($0) + 0.5 - center) / stretch) }
            let sum = weights.reduce(0, +)
            return (first, weights.map { Float($0 / sum) })
        }
    }

    private static func kernel(_ x: Double) -> Double {
        let x = abs(x), a = -0.5
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }
}
