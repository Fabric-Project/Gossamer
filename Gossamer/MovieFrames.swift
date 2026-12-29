import AVFoundation
import GossamerCore
import SwiftUI

/// Small pictures of one movie, as one of its lenses or its LiDAR saw it. Keeps the movie open, and those pictures that were made.
@MainActor @Observable final class MovieFrames
{
    /// The frame at the pointer
    private(set) var current: CGImage?
    /// How wide its pictures are for their height, once one is there
    private(set) var shape: Double?

    /// How far into the movie moment 0 is
    private(set) var start: Double
    /// Its number in the set of movies
    let movie: Int
    /// Whether these show what LiDAR measured
    let isDepth: Bool
    private let source: Task<Source?, Never>, length: Double
    private let made = NSCache<NSNumber, CGImage>()
    @ObservationIgnored private var wanted: Double?
    @ObservationIgnored private var isBusy = false

    /// `movie` is its number in `movies`. With `depth`, shows what that file's LiDAR measured.
    init(_ movies: MovieSet, _ movie: Int, depth: CaptureFile? = nil)
    {
        self.movie = movie
        isDepth = depth != nil
        start = movies.starts[movie]
        length = movies.lengths[movie]
        source = Task.detached {
            if let depth
            {
                return .depth(depth)
            }
            return (try? await movies.asset(movie)).map { .video(Generators($0)) }
        }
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
        guard let image = await source.value?.picture(at: time(moment), slack: slack) else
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
            let source = await source.value
            while let next = wanted
            {
                wanted = nil
                if let image = await source?.frame(at: time(next))
                {
                    current = image
                    keepShape(of: image)
                }
            }
            isBusy = false
        }
    }

    private func keepShape(of image: CGImage)
    {
        let new = Double(image.width) / Double(max(image.height, 1))
        if new != shape
        {
            shape = new
        }
    }
}
