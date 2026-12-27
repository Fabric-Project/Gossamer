import Foundation

/// What InstantGS does at each of its 1000 iterations, or `stretch` times as many. Iterations count from 1, and the last
/// one is `iterations - 1`.
struct Schedule: Sendable {
    enum Event: Equatable, Sendable {
        /// Splits, clones and prunes splats by how well they fit the detail in the photos.
        case structure
        /// Splits splats with large gradients in two along their longest axis.
        case longAxisSplit
        case opacityDecay
        case prune
    }

    var stretch = 1
    /// The highest degree of the harmonics, which let colors depend on the direction.
    var maxDegree = 3
    var iterations: Int { 1000 * stretch }
    /// Final opacities and scales are averages over the iterations after this one.
    var averagingStart: Int { 750 * stretch }
    let averagingDecay: Float = 0.98

    func batch(_ i: Int) -> Int { i < 800 * stretch ? 4 : 2 }
    func downscale(_ i: Int) -> Int { i < 400 * stretch ? 4 : i < 600 * stretch ? 2 : 1 }
    func degree(_ i: Int) -> Int { min(i < 150 * stretch ? 0 : i < 350 * stretch ? 1 : i < 550 * stretch ? 2 : 3, maxDegree) }
    /// How often splats will still split along their longest axis, from iteration `i` on.
    func splitsLeft(_ i: Int) -> Int { (i..<iterations).count { event($0) == .longAxisSplit } }

    func event(_ i: Int) -> Event? {
        guard i % stretch == 0 else { return nil }
        let i = i / stretch
        return switch i {
        case 200, 400, 600: .structure
        case 80...680 where i % 40 == 0: .longAxisSplit
        case 250, 450, 650: .opacityDecay
        case 500, 750: .prune
        default: nil
        }
    }

    func collectsDensityStatistics(_ i: Int) -> Bool { i <= 680 * stretch }
    func collectsDetailStatistics(_ i: Int) -> Bool { i <= 600 * stretch && i % 20 == 0 }

    func rates(_ i: Int, radius: Float) -> LearningRates {
        let t = Float(i) / Float(iterations)
        func decay(_ from: Float, _ to: Float) -> Float { from * pow(to / from, t) }
        return LearningRates(position: decay(1.6e-4, 5e-6) * radius, scale: decay(0.04, 0.01), rotation: decay(0.004, 0.002),
                             opacity: 0.05, dc: 0.0025, rest: 6.5e-4)
    }

    /// For PPISP. The first photos are too rough to tell what a camera did, and near the end everything should settle.
    func cameraRate(_ i: Int) -> Double {
        let t = Double(i) / Double(iterations)
        return 0.01 * min(1, 0.01 + t * 60) * pow(0.01, t)
    }

    func penalties(_ i: Int) -> Penalties {
        let step = (i - 1) / stretch + 1, afterStructure = step > 200 && step <= 700 ? (step - 1) % 200 + 1 : 0
        return Penalties(scale: step <= 700 ? 1e-7 : 0, entropy: afterStructure > 0 && afterStructure <= 100 && i % 2 == 1 ? 0.03 : 0)
    }
}
