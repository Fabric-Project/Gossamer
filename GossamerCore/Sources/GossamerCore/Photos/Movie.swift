import AVFoundation
import Metal
import Synchronization

/// Picks the frames of a movie that make good photos: sharp ones, about evenly spaced along the camera's way.
enum Movie
{
    /// How far the picture should move from one photo to the next, as a share of its width, and how many photos to aim for.
    private static let spacing: Float = 0.05, wanted = 60...250
    /// Each panorama is six photos.
    private static let wantedPanoramas = 60...100, mostPanoramas = 200
    /// Less than this between two photos adds nothing.
    private static let smallestSpacing: Float = 0.015

    /// What was seen of the movies so far, so that other frames can be picked without reading them again.
    private static let seen = Mutex<[String: [Frame]]>([:])

    /// Reads a movie only once, unless it changes.
    private static func seen(_ url: URL, _ isPanorama: Bool, _ progress: (Double) throws -> Void, _ read: () throws -> [Frame]) throws
        -> [Frame]
    {
        let changed = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let key = "\(url.standardizedFileURL.path) \(changed) \(isPanorama)"
        if let known = seen.withLock({ $0[key] })
        {
            try progress(1)
            return known
        }
        let frames = try read()
        seen.withLock { $0[key] = frames }
        return frames
    }

    /// `count` is how many frames to aim for, or nil to go by how far the camera moves.
    static func photos(_ url: URL, _ lens: LensKind = .automatic, count: Int? = nil, _ progress: (Double) throws -> Void) throws
        -> [PhotoInfo]
    {
        let label = lens == .automatic ? Projection.read(movie: url) : nil
        let unreadable = GossamerError.scene("\(url.lastPathComponent) can't be read")
        guard label != .unknown else
        {
            throw unreadable
        }
        // The decoder knows best how large its frames are.
        guard let length = try? length(url), let whole = try? Movie.frames(url, [CMTime(seconds: length / 2, preferredTimescale: 600)])[0]
        else
        {
            throw unreadable
        }
        let isPanorama =
            label == .panorama || lens == .panorama
            || lens == .automatic && label == nil && Panorama.isOne(width: whole.width, height: whole.height, small: whole)
        let frames = try seen(url, isPanorama, progress) { isPanorama ? try look(url, length, progress) : try scan(url, progress) }
        let wanted =
            count.map { max(isPanorama ? min($0, mostPanoramas) : $0, 1) }.map { $0...$0 } ?? (isPanorama ? wantedPanoramas : Self.wanted)
        let chosen = pick(frames, wanted: wanted)
        guard !chosen.isEmpty else
        {
            throw unreadable
        }
        let taken = camera(url)
        return PhotoInfo.arrange(
            chosen.map {
                PhotoInfo(
                    movie: url, time: frames[$0].time, width: whole.width, height: whole.height, camera: taken.name, focal35: taken.focal35)
            }, as: isPanorama ? .panorama : lens
        ).photos
    }

    static func tags(_ asset: AVURLAsset) async throws -> Tags
    {
        var tags = Tags()
        var items: [AVMetadataItem] = []
        for format in try await asset.load(.availableMetadataFormats)
        {
            items += try await asset.loadMetadata(for: format)
        }
        guard let track = try await asset.loadTracks(withMediaType: .video).first else
        {
            return tags
        }
        for format in try await track.load(.availableMetadataFormats)
        {
            items += try await track.loadMetadata(for: format)
        }
        for item in items
        {
            try await read(item, into: &tags)
        }
        if tags.focal35 == 0, let format = try await track.load(.formatDescriptions).first
        {
            tags.focal35 = focal35(format) ?? 0
        }
        return tags
    }

    private static func read(_ item: AVMetadataItem, into tags: inout Tags) async throws
    {
        guard let id = item.identifier?.rawValue.lowercased(),
            let part = id.split(whereSeparator: { "./".contains($0) }).last.map(String.init)
        else
        {
            return
        }
        if id.hasSuffix("focal_length.35mm_equivalent")
        {
            tags.focal35 = try await item.load(.numberValue)?.doubleValue ?? 0
        }
        if ["make", "model", "lens_model"].contains(part), tags.names[part] == nil
        {
            tags.names[part] = try await item.load(.stringValue)
        }
    }

    /// From the field of view, which is in thousandths of a degree
    private static func focal35(_ format: CMFormatDescription) -> Double?
    {
        let field = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_HorizontalFieldOfView) as? NSNumber
        guard let angle = field?.doubleValue, angle > 0, angle < 170_000 else
        {
            return nil
        }
        return 18 / tan(angle / 1000 * .pi / 360)
    }

    private static func camera(_ url: URL) -> (name: String, focal35: Double)
    {
        nonisolated(unsafe) var found = Tags()
        try? wait { found = try await tags(AVURLAsset(url: url)) }
        return (["make", "model", "lens_model"].compactMap { found.names[$0] }.joined(separator: " "), found.focal35)
    }

    private static func length(_ url: URL) throws -> Double
    {
        nonisolated(unsafe) var seconds = 0.0
        try wait { seconds = try await AVURLAsset(url: url).load(.duration).seconds }
        return seconds
    }

    /// Frames that can be read without the ones before them, up to `most`, or evenly spaced ones if there are few.
    private static func quickTimes(_ url: URL, _ length: Double, most: Int) -> [CMTime]
    {
        nonisolated(unsafe) var times: [CMTime] = []
        try? wait {
            guard let track = try await AVURLAsset(url: url).loadTracks(withMediaType: .video).first, track.canProvideSampleCursors,
                let cursor = track.makeSampleCursorAtFirstSampleInDecodeOrder()
            else
            {
                return
            }
            repeat
            {
                if cursor.currentSampleSyncInfo.sampleIsFullSync.boolValue
                {
                    times.append(cursor.presentationTimeStamp)
                }
            } while cursor.stepInDecodeOrder(byCount: 1) == 1
        }
        let few = min(Int(length * 2), wantedPanoramas.lowerBound * 2)
        if times.count < few
        {
            times = (0..<max(few, 1)).map { CMTime(seconds: (Double($0) + 0.5) * length / Double(max(few, 1)), preferredTimescale: 600) }
        }
        let count = min(times.count, most)
        return (0..<count).map { times[$0 * times.count / count] }
    }

    /// Like `scan`, but only sees about one frame per second. Panoramas are huge, and from one frame to the next too little moves to be measured.
    private static func look(_ url: URL, _ length: Double, _ progress: (Double) throws -> Void) throws -> [Frame]
    {
        let times = quickTimes(url, length, most: 400)
        let (width, height, atOnce) = (640, 320, 32)
        let scorer = try FrameScorer(width: width, height: height, gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        for start in stride(from: 0, to: times.count, by: atOnce)
        {
            try progress(Double(start) / Double(times.count))
            let some = Array(times[start..<min(start + atOnce, times.count)])
            let images = try concurrentMap((some.count + 3) / 4) { k in
                try frames(url, Array(some[k * 4..<min(k * 4 + 4, some.count)]), longestSide: width)
            }
            for image in images.joined()
            {
                try scorer.add(gray(image, width, height))
            }
        }
        try scorer.finish()
        try progress(1)
        var way: Float = 0
        return zip(times, scorer.scores).enumerated().map { index, found in
            if index > 0
            {
                way += max(found.1.movement, 0.0005) // Far things hardly move, though the camera does
            }
            return Frame(time: found.0, way: way, sharpness: found.1.sharpness)
        }
    }

    private static func gray(_ image: CGImage, _ width: Int, _ height: Int) throws -> CVPixelBuffer
    {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(
            nil, width, height, kCVPixelFormatType_OneComponent8,
            [kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
        guard let buffer else
        {
            throw GossamerError.gpu("not enough memory for the movie")
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue)?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buffer
    }

    /// Indices of the frames to use: the sharpest near each of a number of evenly spaced places along the way.
    static func pick(_ frames: [Frame], wanted: ClosedRange<Int> = Self.wanted) -> [Int]
    {
        guard let way = frames.last?.way, way > 0 else
        {
            return frames.isEmpty ? [] : [0]
        }
        let count = min(
            max(Int(way / spacing), wanted.lowerBound), wanted.upperBound,
            max(Int(way / (wanted == Self.wanted ? smallestSpacing : 0.002)), 1))
        let step = way / Float(count)
        var chosen: [Int] = []
        var first = 0
        for index in 0...count
        {
            let place = Float(index) * step
            while first < frames.count, frames[first].way < place - 0.5 * step
            {
                first += 1
            }
            // A sudden jump can leave nothing near the place.
            let best = sharpest(frames, from: first, upTo: place + 0.5 * step) ?? (first < frames.count ? first : nil)
            if let best, chosen.last.map({ $0 < best }) ?? true
            {
                chosen.append(best)
            }
        }
        // Where only blurred frames are near a place, its neighbors serve better.
        return chosen.filter { frames[$0].sharpness > 0.5 * bestSharpness(frames, around: $0) }
    }

    private static func sharpest(_ frames: [Frame], from first: Int, upTo way: Float) -> Int?
    {
        var best: Int?
        var index = first
        while index < frames.count, frames[index].way <= way
        {
            if frames[index].sharpness > best.map({ frames[$0].sharpness }) ?? -1
            {
                best = index
            }
            index += 1
        }
        return best
    }

    /// Of the frames less than `spacing` away
    private static func bestSharpness(_ frames: [Frame], around index: Int) -> Float
    {
        var best = frames[index].sharpness
        for direction in [-1, 1]
        {
            var other = index + direction
            while frames.indices.contains(other), abs(frames[other].way - frames[index].way) < spacing
            {
                best = max(best, frames[other].sharpness)
                other += direction
            }
        }
        return best
    }

    /// Reads the whole movie once, small. The GPU looks at frames while the next ones are decoded.
    static func scan(_ url: URL, _ progress: (Double) throws -> Void) throws -> [Frame]
    {
        let failure = GossamerError.scene("\(url.lastPathComponent) can't be read")
        let asset = AVURLAsset(url: url)
        nonisolated(unsafe) var found: Video?
        try? wait {
            guard let track = try await asset.loadTracks(withMediaType: .video).first else
            {
                return
            }
            found = Video(
                track: track, size: try await track.load(.naturalSize), length: try await asset.load(.duration).seconds,
                rate: Double(try await track.load(.nominalFrameRate)))
        }
        guard let video = found, video.size.width > 0, video.size.height > 0, let reader = try? AVAssetReader(asset: asset) else
        {
            throw failure
        }
        let output = smallOutput(video)
        guard reader.canAdd(output) else
        {
            throw failure
        }
        reader.add(output)
        guard reader.startReading() else
        {
            throw failure
        }
        defer { reader.cancelReading() }
        let (times, scores) = try score(output, video, progress)
        guard reader.status == .completed, !times.isEmpty else
        {
            throw failure
        }
        var way: Float = 0
        let frames = zip(times, scores).map { time, score in
            way += score.movement
            return Frame(time: time, way: way, sharpness: score.sharpness)
        }
        try progress(1)
        return frames
    }

    private static func smallOutput(_ video: Video) -> AVAssetReaderTrackOutput
    {
        let scale = min(1, 640 / max(video.size.width, video.size.height))
        let output = AVAssetReaderTrackOutput(
            track: video.track,
            outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelBufferWidthKey as String: Int(video.size.width * scale / 2) * 2,
                kCVPixelBufferHeightKey as String: Int(video.size.height * scale / 2) * 2,
                kCVPixelBufferMetalCompatibilityKey as String: true
            ])
        output.alwaysCopiesSampleData = false
        return output
    }

    private static func score(_ output: AVAssetReaderTrackOutput, _ video: Video, _ progress: (Double) throws -> Void) throws -> (
        times: [CMTime], scores: [FrameScorer.Score]
    )
    {
        guard let device = MTLCreateSystemDefaultDevice() else
        {
            throw GossamerError.gpu("no GPU")
        }
        let gpu = try GPU(device: device)
        var times: [CMTime] = []
        var scorer: FrameScorer?
        while let sample = output.copyNextSampleBuffer()
        {
            guard let pixels = CMSampleBufferGetImageBuffer(sample) else
            {
                continue
            }
            let own =
                try scorer
                ?? FrameScorer(
                    width: CVPixelBufferGetWidth(pixels), height: CVPixelBufferGetHeight(pixels), gpu: gpu,
                    spans: FrameScorer.spans(rate: video.rate))
            scorer = own
            try autoreleasepool { try own.add(pixels) }
            times.append(CMSampleBufferGetPresentationTimeStamp(sample))
            if times.count % 15 == 1
            {
                try progress(min(times.last!.seconds / max(video.length, 0.001), 1))
            }
        }
        try scorer?.finish()
        return (times, scorer?.scores ?? [])
    }

    /// Whole frames, upright and in SDR. A few seconds of movie per call are quickest.
    static func frames(_ url: URL, _ times: [CMTime], longestSide: Int? = nil) throws -> [CGImage]
    {
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        generator.dynamicRangePolicy = .forceSDR
        if let longestSide
        {
            generator.maximumSize = CGSize(width: longestSide, height: longestSide)
        }
        nonisolated(unsafe) var images: [CGImage?] = []
        try wait {
            for time in times
            {
                images.append(try? await generator.image(at: time).image)
            }
        }
        guard images.allSatisfy({ $0 != nil }) else
        {
            throw GossamerError.scene("\(url.lastPathComponent) can't be read")
        }
        return images.map { $0! }
    }

    /// AVFoundation only answers asynchronously. Call from threads that may block.
    static func wait(_ body: @escaping () async throws -> Void) throws
    {
        struct Work: @unchecked Sendable { let run: () async throws -> Void } // The caller waits, so nothing runs at the same time
        let work = Work(run: body)
        let done = DispatchSemaphore(value: 0)
        let failure = Mutex<(any Error)?>(nil)
        Task.detached {
            do
            {
                try await work.run()
            }
            catch
            {
                failure.withLock { $0 = error }
            }
            done.signal()
        }
        done.wait()
        if let error = failure.withLock({ $0 })
        {
            throw error
        }
    }
}
