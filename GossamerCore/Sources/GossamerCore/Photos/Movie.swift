import AVFoundation
import Metal
import Synchronization

/// Picks the frames of a movie that make good photos: sharp ones, about evenly spaced along the camera's way.
enum Movie {
    /// How far the picture should move from one photo to the next, as a share of its width, and how many photos to aim for.
    private static let spacing: Float = 0.05, wanted = 60...250
    /// Less than this between two photos adds nothing.
    private static let smallestSpacing: Float = 0.015

    struct Frame {
        var time: CMTime
        /// How far the picture has moved since the start, in widths.
        var way: Float
        /// Only comparable between frames that show nearly the same.
        var sharpness: Float
    }

    static func photos(_ url: URL, _ progress: (Double) throws -> Void) throws -> [PhotoInfo] {
        let frames = try scan(url, progress), chosen = pick(frames)
        guard let first = chosen.first else { throw GossamerError.scene("\(url.lastPathComponent) can't be read") }
        // The decoder knows best how large its frames are.
        let size = try Movie.frames(url, [frames[first].time])[0]
        return chosen.map { PhotoInfo(movie: url, time: frames[$0].time, width: size.width, height: size.height) }
    }

    /// Indices of the frames to use: the sharpest near each of a number of evenly spaced places along the way.
    static func pick(_ frames: [Frame]) -> [Int] {
        guard let way = frames.last?.way, way > 0 else { return frames.isEmpty ? [] : [0] }
        let count = min(max(Int(way / spacing), wanted.lowerBound), wanted.upperBound, max(Int(way / smallestSpacing), 1))
        let step = way / Float(count)
        var chosen: [Int] = [], i = 0
        for k in 0...count {
            let place = Float(k) * step
            while i < frames.count, frames[i].way < place - 0.5 * step { i += 1 }
            var best: Int?, j = i
            while j < frames.count, frames[j].way <= place + 0.5 * step {
                if frames[j].sharpness > best.map({ frames[$0].sharpness }) ?? -1 { best = j }
                j += 1
            }
            // A sudden jump can leave nothing near the place.
            if best == nil, i < frames.count { best = i }
            if let best, chosen.last.map({ $0 < best }) ?? true { chosen.append(best) }
        }
        // Where only blurred frames are near a place, its neighbors serve better.
        return chosen.filter { i in
            var best = frames[i].sharpness
            for direction in [-1, 1] {
                var j = i + direction
                while frames.indices.contains(j), abs(frames[j].way - frames[i].way) < spacing { best = max(best, frames[j].sharpness); j += direction }
            }
            return frames[i].sharpness > 0.5 * best
        }
    }

    /// Reads the whole movie once, small. The GPU looks at frames while the next ones are decoded.
    static func scan(_ url: URL, _ progress: (Double) throws -> Void) throws -> [Frame] {
        let failure = GossamerError.scene("\(url.lastPathComponent) can't be read")
        let asset = AVURLAsset(url: url)
        nonisolated(unsafe) var found: (track: AVAssetTrack, size: CGSize, length: CMTime)?
        try? wait {
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { return }
            found = (track, try await track.load(.naturalSize), try await asset.load(.duration))
        }
        guard let (track, size, length) = found, size.width > 0, size.height > 0, let reader = try? AVAssetReader(asset: asset) else { throw failure }
        let scale = min(1, 640 / max(size.width, size.height))
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            kCVPixelBufferWidthKey as String: Int(size.width * scale / 2) * 2, kCVPixelBufferHeightKey as String: Int(size.height * scale / 2) * 2,
            kCVPixelBufferMetalCompatibilityKey as String: true])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw failure }
        reader.add(output)
        guard reader.startReading() else { throw failure }
        defer { reader.cancelReading() }
        guard let device = MTLCreateSystemDefaultDevice() else { throw GossamerError.gpu("no GPU") }
        let gpu = try GPU(device: device)

        var times: [CMTime] = [], scorer: FrameScorer?
        while let sample = output.copyNextSampleBuffer() {
            guard let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
            let own = try scorer ?? FrameScorer(width: CVPixelBufferGetWidth(pixels), height: CVPixelBufferGetHeight(pixels), gpu: gpu)
            scorer = own
            try autoreleasepool { try own.add(pixels) }
            times.append(CMSampleBufferGetPresentationTimeStamp(sample))
            if times.count % 15 == 1 { try progress(min(times.last!.seconds / max(length.seconds, 0.001), 1)) }
        }
        guard reader.status == .completed, let scorer else { throw failure }
        try scorer.finish()
        var way: Float = 0
        let frames = zip(times, scorer.scores).map { time, score in
            way += score.movement
            return Frame(time: time, way: way, sharpness: score.sharpness)
        }
        try progress(1)
        return frames
    }

    /// Whole frames, upright and in SDR. A few seconds of movie per call are quickest.
    /// With a `tolerance`, takes frames that are quick to get.
    static func frames(_ url: URL, _ times: [CMTime], longestSide: Int? = nil, tolerance: CMTime = .zero) throws -> [CGImage] {
        try timedFrames(url, times, longestSide: longestSide, tolerance: tolerance).map(\.image)
    }

    /// The same, with the seconds at which each frame really starts.
    static func timedFrames(_ url: URL, _ times: [CMTime], longestSide: Int? = nil, tolerance: CMTime = .zero) throws -> [(image: CGImage, start: Double)] {
        try wait { try await read(url, times, longestSide: longestSide, tolerance: tolerance) { $0 } }.map { ($0.value, $0.start) }
    }

    struct Read<Value: Sendable>: Sendable { var value: Value, start: Double }

    /// Calls `body` with each frame, while the next one is decoded.
    static func read<Value: Sendable>(_ url: URL, _ times: [CMTime], longestSide: Int? = nil, tolerance: CMTime = .zero, _ body: @Sendable (CGImage) throws -> Value) async throws -> [Read<Value>] {
        let found = try await Decoders.shared.use {
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
            generator.appliesPreferredTrackTransform = true
            (generator.requestedTimeToleranceBefore, generator.requestedTimeToleranceAfter) = (tolerance, tolerance)
            generator.dynamicRangePolicy = .forceSDR
            if let longestSide { generator.maximumSize = CGSize(width: longestSide, height: longestSide) }
            var found: [CMTime: Read<Value>] = [:]
            // It leaves out times that come twice, and may answer in another order.
            for await result in generator.images(for: Array(Set(times)).sorted()) {
                try Interruption.check()
                guard case .success(let asked, let image, let actual) = result else { break }
                found[asked] = Read(value: try body(image), start: actual.seconds)
            }
            return found
        }
        let result = times.compactMap { found[$0] }
        guard result.count == times.count else { throw GossamerError.scene("\(url.lastPathComponent) can't be read") }
        return result
    }

    /// AVFoundation only answers asynchronously. Call from threads that may block.
    @discardableResult static func wait<Value>(_ body: @escaping () async throws -> Value) throws -> Value {
        // The caller waits, so nothing runs at the same time.
        let work = Handed(body), answer = Handed<Result<Value, any Error>?>(nil), done = DispatchSemaphore(value: 0)
        Task {
            do { answer.value = .success(try await work.value()) } catch { answer.value = .failure(error) }
            done.signal()
        }
        done.wait()
        return try answer.value!.get()
    }
}

private final class Handed<Value>: @unchecked Sendable {
    var value: Value
    init(_ value: Value) { self.value = value }
}
