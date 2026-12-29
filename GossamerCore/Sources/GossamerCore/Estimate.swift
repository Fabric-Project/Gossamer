import Foundation
import Metal
import simd

/// Guesses how long each step takes from measurements on an M1 Max, then corrects itself by how long steps really take.
struct Estimate
{
    private(set) var planned: [Double]
    private var spent: [Double]
    private var current: Int?
    private var began = Interruption.clock()

    /// Seconds for each step
    init(planned: [Double])
    {
        self.planned = planned
        spent = planned.map { _ in 0 }
    }

    init(photos: [PhotoInfo], longestSide: Int?, matches: MatchCount = .fast, training: TrainingOptions = TrainingOptions(),
        isPlaced: Bool = false)
    {
        let n = Double(photos.count)
        let core = min(n, Double(VGGTMu.typicalCount))
        func megapixels(_ limit: Int?) -> Double
        {
            photos.map { p in
                let scale = limit.map { min(1, Double($0) / Double(max(p.width, p.height))) } ?? 1
                return Double(p.width * p.height) * scale * scale / 1e6
            }.reduce(0, +) / max(n, 1)
        }
        // Comparing more details takes longer, but small photos don't have more.
        let more = min(max((megapixels(1600) - 0.5) / 1.4, 0), 1) * (matches == .fast ? 0 : matches == .balanced ? 0.12 : 0.3)
        self.init(planned: [
            isPlaced ? 2 : 0.5 + 0.02 * n + 0.028 * core, isPlaced ? 0 : 2 + (0.06 + 0.07 * megapixels(1600) + more) * n,
            (11.5 + 8.5 * megapixels(longestSide)) * Double(training.steps) / 1000 * Self.splatTime(training)
        ])
    }

    /// How much longer training takes with this many splats than with as many as the photos ask for.
    static func splatTime(_ training: TrainingOptions) -> Double
    {
        let splats = training.splats.map { Double($0) / 900_000 } ?? TrainingOptions.splatShare(density: training.density)
        return pow(splats, splats < 1 ? 0.24 : 0.4)
    }

    /// Share of the training time that is over after a share of the iterations. Those in the middle take longest: all four photos of a batch are
    /// large by then, and there are more splats than at first.
    static func trainingTime(_ share: Double) -> Double
    {
        let after = [0, 0.09, 0.215, 0.43, 0.81, 1]
        let place = min(max(share, 0), 1) * 5
        let i = min(Int(place), 4)
        return after[i] + (after[i + 1] - after[i]) * (place - Double(i))
    }

    var total: Double { planned.reduce(0, +) }

    mutating func progress(_ step: SplatStep, _ fraction: Double, now: Date = Interruption.clock()) -> SplatProgress
    {
        SplatProgress(step: step, fraction: fraction, remaining: remaining(step.rawValue, fraction, now: now))
    }

    /// Seconds until all is done, with this share of step `i` behind.
    mutating func remaining(_ i: Int, _ fraction: Double, now: Date = Interruption.clock()) -> Double
    {
        if i != current
        {
            if let current
            {
                spent[current] = now.timeIntervalSince(began)
            }
            current = i
            began = now
        }
        let elapsed = now.timeIntervalSince(began)
        // Trust this step's own pace more the further it is.
        let pace = fraction > 0.02 ? elapsed / fraction : planned[i]
        let length = max(planned[i] * (1 - fraction) + pace * fraction, elapsed)
        // Later steps are off by about as much as this Mac was so far.
        let before = planned[..<i].reduce(0, +)
        let speed = before > 0 ? spent[..<i].reduce(0, +) / before : 1
        let later = planned[(i + 1)...].reduce(0, +) * min(max(speed, 0.2), 5)
        return max(length * (1 - fraction), 0) + later
    }
}
