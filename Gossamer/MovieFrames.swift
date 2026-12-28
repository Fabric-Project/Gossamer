import AVFoundation
import GossamerCore
import SwiftUI

/// Small pictures of one movie. Keeps the movie open, and those pictures that were made.
@MainActor @Observable final class MovieFrames
{
    /// The frame at the pointer
    private(set) var current: CGImage?

    /// How far into the movie moment 0 is
    private(set) var start: Double
    private let strip: AVAssetImageGenerator, single: AVAssetImageGenerator, length: Double
    private let made = NSCache<NSNumber, CGImage>()
    @ObservationIgnored private var wanted: Double?
    @ObservationIgnored private var isBusy = false

    init(_ url: URL, start: Double, length: Double)
    {
        self.start = start
        self.length = length
        let asset = AVURLAsset(url: url)
        func generator(_ side: Double) -> AVAssetImageGenerator
        {
            let new = AVAssetImageGenerator(asset: asset)
            new.appliesPreferredTrackTransform = true
            new.dynamicRangePolicy = .forceSDR
            new.maximumSize = CGSize(width: side, height: side)
            return new
        }
        strip = generator(240)
        single = generator(900)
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
        let tolerance = CMTime(seconds: slack, preferredTimescale: 600_000)
        strip.requestedTimeToleranceBefore = tolerance
        strip.requestedTimeToleranceAfter = tolerance
        nonisolated(unsafe) let generator = strip // It may be used from anywhere
        guard let image = try? await generator.image(at: time(moment)).image else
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
        single.requestedTimeToleranceBefore = .zero
        single.requestedTimeToleranceAfter = .zero
        nonisolated(unsafe) let generator = single
        Task {
            while let next = wanted
            {
                wanted = nil
                if let image = try? await generator.image(at: time(next)).image
                {
                    current = image
                }
            }
            isBusy = false
        }
    }
}
