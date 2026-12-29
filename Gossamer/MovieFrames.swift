import AVFoundation
import GossamerCore
import SwiftUI

/// Small pictures of one movie, as one of its lenses saw it. Keeps the movie open, and those pictures that were made.
@MainActor @Observable final class MovieFrames
{
    /// The frame at the pointer
    private(set) var current: CGImage?

    /// How far into the movie moment 0 is
    private(set) var start: Double
    private let generators: Task<Generators?, Never>, length: Double
    private let made = NSCache<NSNumber, CGImage>()
    @ObservationIgnored private var wanted: Double?
    @ObservationIgnored private var isBusy = false

    /// `movie` is its number in `movies`.
    init(_ movies: MovieSet, _ movie: Int)
    {
        start = movies.starts[movie]
        length = movies.lengths[movie]
        generators = Task.detached { (try? await movies.asset(movie)).map { Generators($0) } }
        made.countLimit = 1500
    }

    func move(to start: Double)
    {
        if start != self.start
        {
            self.start = start
            made.removeAllObjects()
        }
    }

    private func time(_ moment: Double) -> CMTime
    {
        CMTime(seconds: min(max(moment + start, 0), max(length - 0.05, 0)), preferredTimescale: 600_000)
    }

    func known(_ moment: Double) -> CGImage?
    {
        made.object(forKey: moment as NSNumber)
    }

    /// A picture from close to `moment`, at most `slack` seconds away.
    func picture(_ moment: Double, slack: Double) async -> CGImage?
    {
        if let known = known(moment)
        {
            return known
        }
        guard let generators = await generators.value else
        {
            return nil
        }
        let tolerance = CMTime(seconds: slack, preferredTimescale: 600_000)
        generators.strip.requestedTimeToleranceBefore = tolerance
        generators.strip.requestedTimeToleranceAfter = tolerance
        guard let image = try? await generators.strip.image(at: time(moment)).image else
        {
            return nil
        }
        made.setObject(image, forKey: moment as NSNumber)
        return image
    }

    /// Makes `current` the frame at `moment`. Leaves out moments that were passed while the last one was read.
    func show(_ moment: Double)
    {
        wanted = moment
        guard !isBusy else
        {
            return
        }
        isBusy = true
        Task {
            let single = await generators.value?.single
            single?.requestedTimeToleranceBefore = .zero
            single?.requestedTimeToleranceAfter = .zero
            while let next = wanted
            {
                wanted = nil
                if let image = try? await single?.image(at: time(next)).image
                {
                    current = image
                }
            }
            isBusy = false
        }
    }
}
