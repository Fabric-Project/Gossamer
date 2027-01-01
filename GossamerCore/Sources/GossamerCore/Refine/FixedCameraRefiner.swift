import Foundation
import simd

/// Makes approximate cameras exact where there are only a few, far apart, that all look at the same place.
///
/// Things look different from 50 degrees to the side, and few details can be told from all others. But the approximate cameras say on
/// which line of the other photo each must be. Comparing only what lies near that line finds many more, and better cameras narrow it down.
///
/// Most of what matches lies on the floor, and a single plane says little about lenses. So its flatness is used as well, and whoever moves
/// about above it is matched at several moments. Off the floor a third camera must agree, for about half of those matches are wrong.
struct FixedCameraRefiner
{
    private let features: [[Features]], candidates: [[Camera]], matcher: LineMatcher, focals: [Double?]
    /// Where features are, per moment and camera
    private let pixels: [[[SIMD2<Double>]]]
    private(set) var log: [String] = []

    /// Every one of the `guesses` has all cameras, in pixels of the photos in which the features were found. Features are listed per moment
    /// and camera. `focals` are those that phones told, one per camera, in pixels of these photos.
    init(_ guesses: [[Camera]], focals: [Double?]? = nil, features: [[Features]], gpu: GPU) throws
    {
        self.focals = focals ?? guesses[0].map { _ in nil }
        candidates = guesses
        self.features = features
        pixels = features.map { $0.map { $0.positions.map { SIMD2<Double>($0) } } }
        matcher = try LineMatcher(features, pixels, gpu: gpu)
    }

    /// Few guesses are good enough to end up at the right cameras, and any may be the one. Wrong cameras fit the floor but nothing else, so
    /// the right ones let the most matches agree.
    mutating func refine(_ progress: (Double) throws -> Void = { _ in }) throws -> Result
    {
        let (tried, failure) = try tryAll { try progress(0.5 * $0) }
        var best: (result: Result, count: Int)?
        for (k, one) in tried.sorted(by: { ($0.count, $1.guess) > ($1.count, $0.guess) }).prefix(3).enumerated()
        {
            try progress(0.5 + 0.5 * Double(k) / 3)
            var attempt = attempt(one.guess, isQuick: false)
            let count = try? attempt.run()
            log += attempt.log
            try Interruption.check()
            guard let count else
            {
                continue
            }
            log.append("guess \(one.guess): \(count) matches off the floor")
            if count > best?.count ?? -1
            {
                best = (attempt.result, count)
            }
        }
        guard let best else
        {
            throw failure ?? GossamerError.scene("Gossamer couldn't work out where these cameras stood")
        }
        return best.result
    }

    private func attempt(_ guess: Int, isQuick: Bool) -> Attempt
    {
        Attempt(candidates[guess], focals: focals, features: features, pixels: pixels, matcher: matcher, isQuick: isQuick)
    }

    /// How many matches off the floor agree with each guess
    private mutating func tryAll(_ progress: (Double) throws -> Void) throws -> (tried: [(guess: Int, count: Int)], failure: (any Error)?)
    {
        var tried: [(guess: Int, count: Int)] = []
        var failure: (any Error)?
        for i in candidates.indices
        {
            try progress(Double(i) / Double(candidates.count))
            var attempt = attempt(i, isQuick: true)
            do
            {
                tried.append((i, try attempt.run()))
            }
            catch
            {
                failure = error
            }
            try Interruption.check()
        }
        log.append("guesses tried: " + tried.map { "\($0.guess): \($0.count)" }.joined(separator: ", ") + " matches off the floor")
        return (tried, failure)
    }
}
