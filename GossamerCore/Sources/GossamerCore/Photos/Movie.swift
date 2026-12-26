import AVFoundation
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

    /// Reads the whole movie once, small.
    private static func scan(_ url: URL, _ progress: (Double) throws -> Void) throws -> [Frame] {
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
            kCVPixelBufferWidthKey as String: Int(size.width * scale / 2) * 2, kCVPixelBufferHeightKey as String: Int(size.height * scale / 2) * 2])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw failure }
        reader.add(output)
        guard reader.startReading() else { throw failure }
        defer { reader.cancelReading() }

        var frames: [Frame] = [], before: Small?, way: Float = 0
        while let sample = output.copyNextSampleBuffer() {
            try autoreleasepool {
                guard let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
                CVPixelBufferLockBaseAddress(pixels, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
                guard let base = CVPixelBufferGetBaseAddressOfPlane(pixels, 0) else { return }
                let small = Small(base.assumingMemoryBound(to: UInt8.self), width: CVPixelBufferGetWidthOfPlane(pixels, 0), height: CVPixelBufferGetHeightOfPlane(pixels, 0),
                                  stride: CVPixelBufferGetBytesPerRowOfPlane(pixels, 0))
                let time = CMSampleBufferGetPresentationTimeStamp(sample)
                way += before.map { small.movement(since: $0) } ?? 0
                frames.append(Frame(time: time, way: way, sharpness: small.sharpness))
                before = small
                if frames.count % 15 == 1 { try progress(min(time.seconds / max(length.seconds, 0.001), 1)) }
            }
        }
        guard reader.status == .completed, !frames.isEmpty else { throw failure }
        try progress(1)
        return frames
    }

    /// Brightness of a frame at a size where movement is quick to measure.
    private struct Small {
        var values: [Int32] = []
        var width, height: Int
        var sharpness: Float

        init(_ p: UnsafePointer<UInt8>, width w: Int, height h: Int, stride: Int) {
            // Energy of the finest detail
            var sum = 0
            for y in Swift.stride(from: 1, to: h - 1, by: 2) {
                let row = p + y * stride
                for x in 1..<w - 1 {
                    let d = 4 * Int(row[x]) - Int(row[x - 1]) - Int(row[x + 1]) - Int(row[x - stride]) - Int(row[x + stride])
                    sum += d * d
                }
            }
            sharpness = Float(sum) / Float(max(w * h / 2, 1))
            let cell = max(1, max(w, h) / 96)
            (width, height) = (w / cell, h / cell)
            values.reserveCapacity(width * height)
            for y in 0..<height { for x in 0..<width {
                var total: Int32 = 0
                for v in 0..<cell { for u in 0..<cell { total += Int32(p[(y * cell + v) * stride + x * cell + u]) } }
                values.append(total / Int32(cell * cell))
            } }
        }

        /// Median distance that patches of the picture moved, in widths.
        func movement(since old: Small) -> Float {
            let side = 12, reach = 12
            guard old.width == width, old.height == height, width > 2 * reach + side, height > 2 * reach + side else { return 0 }
            var moves: [Float] = []
            values.withUnsafeBufferPointer { new in old.values.withUnsafeBufferPointer { old in
                for y in stride(from: reach, through: height - reach - side, by: 10) { for x in stride(from: reach, through: width - reach - side, by: 10) {
                    var low = Int32.max, high = Int32.min
                    for v in 0..<side { for u in 0..<side { let p = old[(y + v) * width + x + u]; low = min(low, p); high = max(high, p) } }
                    guard high - low > 12 else { continue } // Nothing to follow in a plain patch
                    func difference(_ dx: Int, _ dy: Int, _ limit: Int32) -> Int32 {
                        var sum: Int32 = 0
                        for v in 0..<side {
                            let a = (y + v) * width + x, b = (y + v + dy) * width + x + dx
                            for u in 0..<side { sum += abs(old[a + u] - new[b + u]) }
                            if sum >= limit { return limit }
                        }
                        return sum
                    }
                    // Staying put wins ties, so that noise is not movement.
                    var best = difference(0, 0, .max), move = SIMD2<Int>.zero
                    if best > 144 { for dy in -reach...reach { for dx in -reach...reach {
                        let d = difference(dx, dy, best)
                        if d < best { (best, move) = (d, SIMD2(dx, dy)) }
                    } } }
                    moves.append(Float(move.x * move.x + move.y * move.y).squareRoot())
                } }
            } }
            return moves.isEmpty ? 0 : moves.sorted()[moves.count / 2] / Float(width)
        }
    }

    /// Whole frames, upright and in SDR. A few seconds of movie per call are quickest.
    /// With a `tolerance`, takes frames that are quick to get.
    static func frames(_ url: URL, _ times: [CMTime], longestSide: Int? = nil, tolerance: CMTime = .zero) throws -> [CGImage] {
        try timedFrames(url, times, longestSide: longestSide, tolerance: tolerance).map(\.image)
    }

    /// The same, with the seconds at which each frame really starts.
    static func timedFrames(_ url: URL, _ times: [CMTime], longestSide: Int? = nil, tolerance: CMTime = .zero) throws -> [(image: CGImage, start: Double)] {
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        generator.appliesPreferredTrackTransform = true
        (generator.requestedTimeToleranceBefore, generator.requestedTimeToleranceAfter) = (tolerance, tolerance)
        generator.dynamicRangePolicy = .forceSDR
        if let longestSide { generator.maximumSize = CGSize(width: longestSide, height: longestSide) }
        nonisolated(unsafe) var found: [CMTime: (CGImage, Double)] = [:]
        let check = Interruption.check
        // All at once, so that the next frame decodes while this one is handed over
        try wait {
            for await result in generator.images(for: Array(Set(times)).sorted()) {
                try check()
                guard case .success(let asked, let image, let actual) = result else { return }
                found[asked] = (image, actual.seconds)
            }
        }
        let images = times.compactMap { found[$0] }
        guard images.count == times.count else { throw GossamerError.scene("\(url.lastPathComponent) can't be read") }
        return images
    }

    /// AVFoundation only answers asynchronously. Call from threads that may block.
    static func wait(_ body: @escaping () async throws -> Void) throws {
        struct Work: @unchecked Sendable { let run: () async throws -> Void } // The caller waits, so nothing runs at the same time
        let work = Work(run: body)
        let done = DispatchSemaphore(value: 0), failure = Mutex<(any Error)?>(nil)
        Task.detached {
            do { try await work.run() } catch { failure.withLock { $0 = error } }
            done.signal()
        }
        done.wait()
        if let error = failure.withLock({ $0 }) { throw error }
    }
}

/// Reads the frames of one stretch of a movie in a single pass, a few at a time. `Movie.timedFrames` starts over at the last key frame with every
/// call, and copies each frame through a `CGImage`.
final class FrameReader: @unchecked Sendable { // Used by one thread at a time
    private let url: URL, info: PhotoInfo, device: MTLDevice
    private var reader: AVAssetReader?, output: AVAssetReaderTrackOutput?
    private var current: CMSampleBuffer?, upcoming: CMSampleBuffer?

    /// `info` is any frame of this movie.
    init(_ info: PhotoInfo, from start: CMTime, to end: CMTime, device: MTLDevice) {
        (url, self.info, self.device) = (info.url, info, device)
        let asset = AVURLAsset(url: url)
        nonisolated(unsafe) var found: (track: AVAssetTrack, turn: CGAffineTransform, format: CMFormatDescription?)?
        try? Movie.wait {
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { return }
            found = (track, try await track.load(.preferredTransform), try await track.load(.formatDescriptions).first)
        }
        // Frames that need turning or a smaller range of brightness are left to `Movie`.
        guard let (track, turn, format) = found, turn.isIdentity, let format, let reader = try? AVAssetReader(asset: asset) else { return }
        let curve = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String
        guard curve != kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ as String, curve != kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG as String else { return }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { return }
        reader.add(output)
        let margin = CMTime(value: 1, timescale: 5)
        reader.timeRange = CMTimeRange(start: max(start - margin, .zero), end: end + margin)
        guard reader.startReading() else { return }
        (self.reader, self.output) = (reader, output)
        upcoming = output.copyNextSampleBuffer()
    }

    deinit { reader?.cancelReading() }

    /// False if it falls back to `Movie.timedFrames`.
    var readsStraight: Bool { output != nil }

    /// The frames that show at `times`, which only ever go forward, and the seconds at which each really starts.
    func next(_ times: [CMTime]) throws -> [(photo: DecodedPhoto, start: Double)] {
        guard let output else { return try whole(times) }
        var result: [(photo: DecodedPhoto, start: Double)] = []
        for (k, time) in times.enumerated() {
            try Interruption.check()
            while let next = upcoming, CMSampleBufferGetPresentationTimeStamp(next) <= time { (current, upcoming) = (next, output.copyNextSampleBuffer()) }
            guard let current, let pixels = CMSampleBufferGetImageBuffer(current), let photo = try DecodedPhoto(pixels, info, device: device) else {
                self.output = nil
                return try result + whole(Array(times[k...]))
            }
            result.append((photo, CMSampleBufferGetPresentationTimeStamp(current).seconds))
        }
        return result
    }

    private func whole(_ times: [CMTime]) throws -> [(photo: DecodedPhoto, start: Double)] {
        try Movie.timedFrames(url, times).map { (try DecodedPhoto($0.image, info, device: device), $0.start) }
    }
}
