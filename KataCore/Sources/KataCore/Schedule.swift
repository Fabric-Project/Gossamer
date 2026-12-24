import Foundation

/// What InstantGS does at each of its 1000 iterations. Iterations count from 1, and the last one is `iterations - 1`.
struct Schedule: Sendable {
    enum Event: Equatable, Sendable {
        /// Splits, clones and prunes splats by how well they fit the detail in the photos.
        case structure
        /// Splits splats with large gradients in two along their longest axis.
        case longAxisSplit
        case opacityDecay
        case prune
    }

    let iterations = 1000
    /// Final opacities and scales are averages over the iterations after this one.
    let averagingStart = 750
    let averagingDecay: Float = 0.98

    func batch(_ i: Int) -> Int { i < 800 ? 4 : 2 }
    func downscale(_ i: Int) -> Int { i < 400 ? 4 : i < 600 ? 2 : 1 }
    func degree(_ i: Int) -> Int { i < 150 ? 0 : i < 350 ? 1 : i < 550 ? 2 : 3 }

    func event(_ i: Int) -> Event? {
        switch i {
        case 200, 400, 600: .structure
        case 80...680 where i % 40 == 0: .longAxisSplit
        case 250, 450, 650: .opacityDecay
        case 500, 750: .prune
        default: nil
        }
    }

    func collectsDensityStatistics(_ i: Int) -> Bool { i <= 680 }
    func collectsDetailStatistics(_ i: Int) -> Bool { i <= 600 && i % 20 == 0 }

    func rates(_ i: Int, radius: Float) -> LearningRates {
        let t = Float(i) / Float(iterations)
        func decay(_ from: Float, _ to: Float) -> Float { from * pow(to / from, t) }
        return LearningRates(position: decay(1.6e-4, 5e-6) * radius, scale: decay(0.04, 0.01), rotation: decay(0.004, 0.002),
                             opacity: 0.05, dc: 0.0025, rest: 6.5e-4)
    }

    func penalties(_ i: Int) -> Penalties {
        let afterStructure = i > 200 && i <= 700 ? (i - 1) % 200 + 1 : 0
        return Penalties(scale: i <= 700 ? 1e-7 : 0, entropy: afterStructure <= 100 && afterStructure % 2 == 1 ? 0.03 : 0)
    }
}
