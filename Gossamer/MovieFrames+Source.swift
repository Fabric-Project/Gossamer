import AVFoundation
import GossamerCore

extension MovieFrames
{
    /// Where the pictures come from
    enum Source: Sendable
    {
        case video(Generators)
        case depth(CaptureFile)

        /// Reading depth blocks, so it stays away from Swift's own threads.
        private static let queue = {
            let queue = OperationQueue()
            queue.maxConcurrentOperationCount = 3
            queue.qualityOfService = .userInitiated
            return queue
        }()

        /// A small one from at most `slack` seconds away
        func picture(at time: CMTime, slack: Double) async -> CGImage?
        {
            switch self
            {
            case .video(let generators): await Self.image(generators.strip, at: time, slack: slack)
            // All between is read, and LiDAR measures often enough.
            case .depth(let file): await Self.depth(file, at: time)
            }
        }

        /// The one at `time`
        func frame(at time: CMTime) async -> CGImage?
        {
            switch self
            {
            case .video(let generators): await Self.image(generators.single, at: time, slack: 0)
            case .depth(let file): await Self.depth(file, at: time)
            }
        }

        private static func image(_ generator: AVAssetImageGenerator, at time: CMTime, slack: Double) async -> CGImage?
        {
            let tolerance = CMTime(seconds: slack, preferredTimescale: 600_000)
            generator.requestedTimeToleranceBefore = tolerance
            generator.requestedTimeToleranceAfter = tolerance
            return try? await generator.image(at: time).image
        }

        private static func depth(_ file: CaptureFile, at time: CMTime) async -> CGImage?
        {
            await withCheckedContinuation { done in
                queue.addOperation { done.resume(returning: (try? file.depths(at: [time], tolerance: 0.05))?[0]?.image()) }
            }
        }
    }
}
