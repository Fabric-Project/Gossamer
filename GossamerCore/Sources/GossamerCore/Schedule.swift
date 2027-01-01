import Foundation

/// What InstantGS does at each of its 1000 iterations, spread over at least as many. Iterations count from 1, and the
/// last one is `iterations - 1`.
struct Schedule: Sendable
{
    var iterations = 1000
    /// The highest degree of the harmonics, which let colors depend on the direction.
    var maxDegree = 3
    /// Whether it goes on with a finished splat: as in the last steps, and never changes how many splats there are
    var refines = false
    /// Photos seen per iteration, on average.
    static let photosPerIteration = 3.6
    /// The iteration of InstantGS that `i` stands for.
    private func usual(_ i: Int) -> Int
    {
        i * 1000 / iterations
    }
    /// Final opacities and scales are averages over the iterations after this one.
    var averagingStart: Int { (750 * iterations + 999) / 1000 }
    let averagingDecay: Float = 0.98

    func batch(_ i: Int) -> Int
    {
        !refines && usual(i) < 800 ? 4 : 2
    }
    func downscale(_ i: Int) -> Int
    {
        refines ? 1 : usual(i) < 400 ? 4 : usual(i) < 600 ? 2 : 1
    }
    func degree(_ i: Int) -> Int
    {
        refines ? maxDegree : min(usual(i) < 150 ? 0 : usual(i) < 350 ? 1 : usual(i) < 550 ? 2 : 3, maxDegree)
    }
    /// How often splats will still split along their longest axis, from iteration `i` on.
    func splitsLeft(_ i: Int) -> Int
    {
        (i..<iterations).count { event($0) == .longAxisSplit }
    }

    func event(_ i: Int) -> Event?
    {
        guard !refines, usual(i) != usual(i - 1) else
        {
            return nil
        }
        return
            switch usual(i)
        {
        case 200, 400, 600: .structure
        case 80...680 where usual(i) % 40 == 0: .longAxisSplit
        case 250, 450, 650: .opacityDecay
        case 500, 750: .prune
        default: nil
        }
    }

    func collectsDensityStatistics(_ i: Int) -> Bool
    {
        !refines && i * 1000 <= 680 * iterations
    }
    func collectsDetailStatistics(_ i: Int) -> Bool
    {
        !refines && i * 1000 <= 600 * iterations && i % 20 == 0
    }

    /// Whether anything will still add, split or remove splats
    func changesCount(after i: Int) -> Bool
    {
        (i + 1..<iterations).contains { ![nil, .opacityDecay].contains(event($0)) }
    }
    /// Whether detail will still be measured, or decide about splats
    func needsDetail(after i: Int) -> Bool
    {
        (i + 1..<iterations).contains { collectsDetailStatistics($0) || event($0) == .structure }
    }

    func rates(_ i: Int, radius: Float) -> LearningRates
    {
        let t = refines ? 1 : Float(i) / Float(iterations)
        func decay(_ from: Float, _ to: Float) -> Float
        {
            from * pow(to / from, t)
        }
        return LearningRates(
            position: decay(1.6e-4, 5e-6) * radius, scale: decay(0.04, 0.01), rotation: decay(0.004, 0.002),
            opacity: 0.05, dc: 0.0025, rest: 6.5e-4,
            velocity: decay(1.6e-3, 5e-5) * radius, time: decay(2e-3, 2e-4), duration: decay(0.02, 0.005))
    }

    /// For PPISP. The first photos are too rough to tell what a camera did, and near the end everything should settle.
    func cameraRate(_ i: Int) -> Double
    {
        let t = refines ? 1 : Double(i) / Double(iterations)
        return 0.01 * min(1, 0.01 + t * 60) * pow(0.01, t)
    }

    /// For `CameraPoses`, in pixels. Before a tenth of all steps, splats haven't found their places yet. When going on, cameras stay where they are.
    func poseRate(_ i: Int) -> Double
    {
        let t = Double(i) / Double(iterations)
        return refines || t < 0.1 ? 0 : 0.1 * pow(0.01, t)
    }

    /// For `CameraTiming`, in seconds. Before a fifth of all steps, things haven't found their way yet. When going on, clocks stay as they are.
    func timingRate(_ i: Int) -> Double
    {
        let t = Double(i) / Double(iterations)
        return refines || t < 0.2 ? 0 : 1e-4 * pow(0.1, t)
    }

    /// Dropout grows as splats get better at fitting single photos.
    func dropoutShare(_ i: Int) -> Float
    {
        refines ? 1 : Float(i) / Float(iterations)
    }

    /// Whether splats that no photo asks for fade by now, see `TrainingOptions.fade`.
    func fades(_ i: Int) -> Bool
    {
        i * 1000 > 50 * iterations
    }

    func penalties(_ i: Int) -> Penalties
    {
        guard !refines else
        {
            return Penalties(scale: 0, entropy: 0)
        }
        let step = usual(i - 1) + 1
        let afterStructure = step > 200 && step <= 700 ? (step - 1) % 200 + 1 : 0
        return Penalties(scale: step <= 700 ? 1e-7 : 0, entropy: afterStructure > 0 && afterStructure <= 100 && i % 2 == 1 ? 0.03 : 0)
    }
}
