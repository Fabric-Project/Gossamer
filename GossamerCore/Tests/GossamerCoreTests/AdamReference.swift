import Foundation

@testable import GossamerCore

/// The optimizer once more, slowly and in 64 bits
struct AdamReference
{
    /// Numbers per splat
    static let width = Splat.floatCount + SplatModel.restCount
    private static let beta1 = 0.6, beta2 = 0.9985

    private(set) var parameters: [Double]
    private var means: [Double], squares: [Double]
    private let splatCount: Int
    /// The splat that no camera sees
    private let hidden: Int

    init(parameters: [Double], splatCount: Int, hidden: Int)
    {
        self.parameters = parameters
        self.splatCount = splatCount
        self.hidden = hidden
        means = [Double](repeating: 0, count: parameters.count)
        squares = means
    }

    /// The parameters in the form that the renderer takes
    var model: (splats: [Splat], rest: [Float])
    {
        let rows = (0..<splatCount).map { i in parameters[i * Self.width..<(i + 1) * Self.width].map { Float($0) } }
        return (rows.map { Splat(floats: Array($0.prefix(14))) }, rows.flatMap { $0.dropFirst(14) })
    }

    mutating func step(
        _ step: Int, _ gradient: [Double], _ rates: LearningRates, scalePenalty: Double, entropyPenalty: Double, fade: Double
    )
    {
        for i in 0..<splatCount where i != hidden
        {
            let first = i * Self.width
            let own = Array(gradient[first..<first + Self.width])
            let opacity = 1 / (1 + exp(-parameters[first + 10]))
            // Each view contributes weight / (visible splats in that view). All but the hidden one are visible in both.
            let entropy = entropyPenalty * 2 / Double(splatCount - 1) * opacity * (1 - opacity) * -parameters[first + 10]
            for k in 0..<Self.width
            {
                let penalty = (3..<6).contains(k) ? scalePenalty * exp(parameters[first + k]) : k == 10 ? entropy : 0
                apply(first + k, step, own[k], square: Self.square(own, k), Double(Self.rate(k, rates)), penalty)
            }
            let faded = fade * fade / (1 + exp(-parameters[first + 10])) // Two views see it
            parameters[first + 10] = log(faded / (1 - faded))
        }
    }

    private static func rate(_ k: Int, _ rates: LearningRates) -> Float
    {
        switch k
        {
        case ..<3: rates.position
        case ..<6: rates.scale
        case ..<10: rates.rotation
        case 10: rates.opacity
        case ..<14: rates.dc
        default: rates.rest
        }
    }

    /// Colors share one second moment.
    private static func square(_ gradient: [Double], _ k: Int) -> Double
    {
        guard k >= 11 else
        {
            return gradient[k] * gradient[k]
        }
        let first = 11 + (k - 11) / 3 * 3
        return (gradient[first] * gradient[first] + gradient[first + 1] * gradient[first + 1] + gradient[first + 2] * gradient[first + 2])
            / 3
    }

    private mutating func apply(_ at: Int, _ step: Int, _ gradient: Double, square: Double, _ rate: Double, _ penalty: Double)
    {
        means[at] = Self.beta1 * means[at] + (1 - Self.beta1) * gradient
        squares[at] = Self.beta2 * squares[at] + (1 - Self.beta2) * square
        let denominator = (squares[at] / (1 - pow(Self.beta2, Double(step)))).squareRoot() + 1e-8
        let mean = means[at] / (1 - pow(Self.beta1, Double(step)))
        parameters[at] -= rate * (mean / denominator + min(max(penalty / denominator, -10), 10))
    }
}
