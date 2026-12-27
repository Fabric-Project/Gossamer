import AVFoundation
import simd

/// Distances that LiDAR measured, upright.
public struct DepthPicture: Sendable {
    public var time: CMTime
    public var width, height: Int
    /// In meters along the view, row by row. Infinite where unknown.
    public var meters: [Float]

    /// Turned a quarter clockwise, `count` times
    func turned(_ count: Int) -> DepthPicture {
        guard count > 0 else { return self }
        var result = DepthPicture(time: time, width: height, height: width, meters: meters)
        for y in 0..<width { for x in 0..<height { result.meters[y * height + x] = meters[(height - 1 - x) * width + y] } }
        return result.turned(count - 1)
    }
}

/// A movie made by Gossamer Capture, see docs/CAPTURE.md. Reading blocks.
public struct CaptureFile: Sendable {
    public let url: URL
    public let info: CaptureInfo
    /// The video track of each of `info.lenses`
    public let videos: [CMPersistentTrackID]
    /// Whether it has LiDAR's depth, which matches the first video
    public let depth: CMPersistentTrackID?
    /// How often stored pixels have to be turned a quarter clockwise to be upright
    let quarterTurns: Int

    /// Nil for any other movie.
    public init?(_ url: URL) {
        nonisolated(unsafe) var found: (info: CaptureInfo, videos: [CMPersistentTrackID], depth: CMPersistentTrackID?, transform: CGAffineTransform)?
        try? Movie.wait {
            let asset = AVURLAsset(url: url)
            guard let item = AVMetadataItem.metadataItems(from: try await asset.loadMetadata(for: .quickTimeMetadata), filteredByIdentifier: AVMetadataIdentifier(CaptureKeys.info)).first,
                  let text = try await item.load(.stringValue) else { return }
            var info = try JSONDecoder().decode(CaptureInfo.self, from: Data(text.utf8))
            var videos: [CMPersistentTrackID] = [], depth: CMPersistentTrackID?, transform = CGAffineTransform.identity
            for track in try await asset.loadTracks(withMediaType: .video) {
                guard let format = try await track.load(.formatDescriptions).first else { continue }
                if CMFormatDescriptionGetMediaSubType(format) == kCVPixelFormatType_DepthFloat16 { depth = track.trackID; continue }
                if videos.isEmpty { transform = try await track.load(.preferredTransform) }
                videos.append(track.trackID)
            }
            // A camera that never delivered leaves no track. It can't be the first one: without that, nothing is saved.
            guard !videos.isEmpty, videos.count <= info.lenses.count else { return }
            info.lenses.removeLast(info.lenses.count - videos.count)
            found = (info, videos, depth, transform)
        }
        guard let found else { return nil }
        (self.url, info, videos, depth) = (url, found.info, found.videos, found.depth)
        let turn = found.transform
        quarterTurns = turn.b > 0.5 ? 1 : turn.a < -0.5 ? 2 : turn.b < -0.5 ? 3 : 0
    }

    /// What was measured closest to each of `times`, but at most `tolerance` seconds from it.
    public func depths(at times: [CMTime], tolerance: Double = 0.02) throws -> [DepthPicture?] {
        guard let depth else { return times.map { _ in nil } }
        var result = [DepthPicture?](repeating: nil, count: times.count)
        let order = times.indices.sorted { times[$0] < times[$1] }
        // Of the frames so far, the last one, for the next may be closer.
        var next = 0, last: (time: CMTime, pixels: CVPixelBuffer)?
        func settle(before time: CMTime?, _ following: CVPixelBuffer?) {
            while next < order.count {
                let wanted = times[order[next]]
                if let time, wanted > time { return }
                let candidates = [last, time.flatMap { t in following.map { (t, $0) } }].compactMap { $0 }
                if let best = candidates.min(by: { abs(($0.0 - wanted).seconds) < abs(($1.0 - wanted).seconds) }), abs((best.0 - wanted).seconds) <= tolerance {
                    result[order[next]] = Self.picture(best.1, best.0).turned(quarterTurns)
                }
                next += 1
            }
        }
        try read(depth, media: .video, as: kCVPixelFormatType_DepthFloat16) { sample in
            guard let pixels = CMSampleBufferGetImageBuffer(sample) else { return true }
            let time = CMSampleBufferGetPresentationTimeStamp(sample)
            settle(before: time, pixels)
            last = (time, pixels)
            return next < order.count
        }
        settle(before: nil, nil)
        return result
    }

    private static func picture(_ pixels: CVPixelBuffer, _ time: CMTime) -> DepthPicture {
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        let (w, h, stride) = (CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels), CVPixelBufferGetBytesPerRow(pixels))
        var meters = [Float](repeating: .infinity, count: w * h)
        for y in 0..<h {
            let row = (CVPixelBufferGetBaseAddress(pixels)! + y * stride).assumingMemoryBound(to: Float16.self)
            for x in 0..<w where row[x] > 0 { meters[y * w + x] = Float(row[x]) } // Not NaN either
        }
        return DepthPicture(time: time, width: w, height: h, meters: meters)
    }

    /// How the phone moved, from first to last.
    public func motion() throws -> [MotionSample] { try items(CaptureKeys.motion).flatMap { MotionSample.decode($0) }.sorted { $0.time < $1.time } }

    /// What the cameras were set to, whenever that changed.
    public func lensSamples() throws -> [LensSample] { try items(CaptureKeys.lens).flatMap { try JSONDecoder().decode([LensSample].self, from: $0) }.sorted { $0.time < $1.time } }

    public func clockSamples() throws -> [ClockSample] { try items(CaptureKeys.clock).flatMap { try JSONDecoder().decode([ClockSample].self, from: $0) }.sorted { $0.time < $1.time } }

    /// Turns seconds of this movie into seconds of the clock that all phones share, also over long takes, where clocks drift apart.
    public func sharedTime() throws -> CaptureTime { CaptureTime(info, try clockSamples()) }

    // MARK: Reading

    private func items(_ key: String) throws -> [Data] {
        nonisolated(unsafe) var id: CMPersistentTrackID?
        try Movie.wait {
            for track in try await AVURLAsset(url: url).loadTracks(withMediaType: .metadata) {
                for format in try await track.load(.formatDescriptions) where format.identifiers.contains(key) { id = track.trackID }
            }
        }
        guard let id else { return [] }
        nonisolated(unsafe) var items: [AVMetadataItem] = [], found: [Data] = []
        try read(id, media: .metadata) { sample in
            items += AVTimedMetadataGroup(sampleBuffer: sample)?.items.filter { $0.identifier?.rawValue == key } ?? []
            return true
        }
        try Movie.wait { for item in items { if let data = try await item.load(.dataValue) { found.append(data) } } }
        return found
    }

    /// Hands over the samples of a track, until `body` returns false. Without a `format` they come as they are stored, and their times don't count what
    /// is empty before the first one.
    private func read(_ id: CMPersistentTrackID, media: AVMediaType, as format: OSType? = nil, _ body: (CMSampleBuffer) -> Bool) throws {
        let failure = GossamerError.scene("\(url.lastPathComponent) can't be read"), asset = AVURLAsset(url: url)
        nonisolated(unsafe) var track: AVAssetTrack?
        try Movie.wait { track = try await asset.loadTracks(withMediaType: media).first { $0.trackID == id } }
        guard let track, let reader = try? AVAssetReader(asset: asset) else { throw failure }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: format.map { [kCVPixelBufferPixelFormatTypeKey as String: $0] })
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw failure }
        reader.add(output)
        guard reader.startReading() else { throw failure }
        while let sample = output.copyNextSampleBuffer() {
            guard CMSampleBufferGetNumSamples(sample) > 0 else { continue }
            if autoreleasepool(invoking: { !body(sample) }) { reader.cancelReading(); return }
        }
        guard reader.status == .completed else { throw failure }
    }
}

/// How seconds of a movie relate to the clock that all phones share: a straight line through what was measured, the surer the more it counts.
public struct CaptureTime: Sendable {
    /// Shared nanoseconds at second 0
    public let start: Double
    /// Shared nanoseconds per second of the movie
    public let rate: Double

    init(_ info: CaptureInfo, _ samples: [ClockSample]) {
        let base = Double(info.start)
        // Numbers relative to the start, for nanoseconds since a phone was switched on are too long to square.
        let points = samples.map { (x: $0.time, y: Double($0.shared - info.start) - $0.time * 1e9, w: 1 / pow(Double(max($0.error, 50_000)), 2)) }
        let sum = points.reduce(0) { $0 + $1.w }, x = points.reduce(0) { $0 + $1.w * $1.x } / max(sum, 1e-300), y = points.reduce(0) { $0 + $1.w * $1.y } / max(sum, 1e-300)
        let spread = points.reduce(0) { $0 + $1.w * ($1.x - x) * ($1.x - x) }
        guard points.count >= 2, let first = points.first, let last = points.last else { (start, rate) = (base, 1e9); return }
        // Over less than 20 s, drift is smaller than what is measured wrong. No quartz is off by more than 100 ppm.
        let slope = last.x - first.x > 20 && spread > 0 ? points.reduce(0) { $0 + $1.w * ($1.x - x) * ($1.y - y) } / spread : 0, drift = min(max(slope, -1e5), 1e5)
        (start, rate) = (base + y - drift * x, 1e9 + drift)
    }

    public func shared(_ seconds: Double) -> Double { start + seconds * rate }
    /// The second of the movie at a moment of the shared clock
    public func seconds(_ shared: Double) -> Double { (shared - start) / rate }
}
