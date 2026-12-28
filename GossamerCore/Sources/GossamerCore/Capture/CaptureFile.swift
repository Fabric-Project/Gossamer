import AVFoundation
import CoreGraphics
import GossamerTracking
import Synchronization
import simd

/// Distances that LiDAR measured, upright.
public struct DepthPicture: Sendable {
    public var time: CMTime
    public var width, height: Int
    /// In meters along the view, row by row. Infinite where unknown.
    public var meters: [Float]

    /// Turned a quarter clockwise, `count` times
    public func turned(_ count: Int) -> DepthPicture {
        guard count > 0 else { return self }
        var result = DepthPicture(time: time, width: height, height: width, meters: meters)
        for y in 0..<width { for x in 0..<height { result.meters[y * height + x] = meters[(height - 1 - x) * width + y] } }
        return result.turned(count - 1)
    }

    /// Near is red, and as far as LiDAR can be trusted is blue. Black where it is unknown or farther, or clear if that `isClear`. Each color step is the same
    /// share of the distance.
    public func image(isClear: Bool = false) -> CGImage? {
        let nearest: Float = 0.25, range = log(Lidar.farthest / nearest)
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for (i, z) in meters.enumerated() {
            let x = 1 - max(log(z / nearest), 0) / range
            // Google's Turbo colors, as the polynomials that Ruofei Du fitted to them
            let a = SIMD4<Float>(1, x, x * x, x * x * x), b = SIMD2<Float>(a.w * x, a.w * x * x)
            let color = z < Lidar.farthest ? SIMD3(simd_dot(a, [0.13572138, 4.61539260, -42.66032258, 132.13108234]) + simd_dot(b, [-152.94239396, 59.28637943]),
                                                   simd_dot(a, [0.09140261, 2.19418839, 4.84296658, -14.18503333]) + simd_dot(b, [4.27729857, 2.82956604]),
                                                   simd_dot(a, [0.10667330, 12.64194608, -60.58204836, 110.36276771]) + simd_dot(b, [-89.90310912, 27.34824973])) : .zero
            for k in 0..<3 { bytes[i * 4 + k] = UInt8(min(max(color[k], 0), 1) * 255) }
            if isClear, !(z < Lidar.farthest) { bytes[i * 4 + 3] = 0 }
        }
        guard let data = CGDataProvider(data: Data(bytes) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: (isClear ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast).rawValue), provider: data, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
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
    /// Whether it tells how the phone moved
    public let hasMotion: Bool
    /// How often stored pixels have to be turned a quarter clockwise to be upright
    let quarterTurns: Int

    /// Nil for any other movie.
    public init?(_ url: URL) {
        nonisolated(unsafe) var found: (info: CaptureInfo, videos: [CMPersistentTrackID], depth: CMPersistentTrackID?, transform: CGAffineTransform, hasMotion: Bool)?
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
            var hasMotion = false
            for track in try await asset.loadTracks(withMediaType: .metadata) {
                for format in try await track.load(.formatDescriptions) where format.identifiers.contains(CaptureKeys.motion) { hasMotion = true }
            }
            // A camera that never delivered leaves no track. It can't be the first one: without that, nothing is saved.
            guard !videos.isEmpty, videos.count <= info.lenses.count else { return }
            info.lenses.removeLast(info.lenses.count - videos.count)
            found = (info, videos, depth, transform, hasMotion)
        }
        guard let found else { return nil }
        (self.url, info, videos, depth, hasMotion) = (url, found.info, found.videos, found.depth, found.hasMotion)
        let turn = found.transform
        quarterTurns = turn.b > 0.5 ? 1 : turn.a < -0.5 ? 2 : turn.b < -0.5 ? 3 : 0
    }

    private static let known = Mutex<[String: CaptureFile?]>([:])

    /// The same, but reads a movie only once, unless it changes.
    public static func known(_ url: URL) -> CaptureFile? {
        guard let changed = try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date else { return nil }
        let key = "\(url.standardizedFileURL.path) \(changed.timeIntervalSince1970)"
        if let file = known.withLock({ $0[key] }) { return file }
        let file = CaptureFile(url)
        known.withLock { $0[key] = .some(file) }
        return file
    }

    /// What it has besides one picture and sound, such as "2 cameras, LiDAR, motion"
    public var contents: String { [videos.count > 1 ? "\(videos.count) cameras" : nil, depth == nil ? nil : "LiDAR", hasMotion ? "motion" : nil].compactMap { $0 }.joined(separator: ", ") }

    /// What was measured closest to each of `times`, but at most `tolerance` seconds from it.
    public func depths(at times: [CMTime], tolerance: Double = 0.02) throws -> [DepthPicture?] { try depths(at: times, tolerance: tolerance, isUpright: true) }

    private func depths(at times: [CMTime], tolerance: Double, isUpright: Bool) throws -> [DepthPicture?] {
        guard let depth, let first = times.min(), let end = times.max() else { return times.map { _ in nil } }
        let margin = CMTime(seconds: tolerance + 0.1, preferredTimescale: 600)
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
                    result[order[next]] = Self.picture(best.1, best.0).turned(isUpright ? quarterTurns : 0)
                }
                next += 1
            }
        }
        try read(depth, media: .video, as: kCVPixelFormatType_DepthFloat16, within: CMTimeRange(start: max(first - margin, .zero), end: end + margin)) { sample in
            guard let pixels = CMSampleBufferGetImageBuffer(sample) else { return true }
            let time = CMSampleBufferGetPresentationTimeStamp(sample)
            settle(before: time, pixels)
            last = (time, pixels)
            return next < order.count
        }
        settle(before: nil, nil)
        return result
    }

    /// As it is stored, from half floats
    static func picture(_ pixels: CVPixelBuffer, _ time: CMTime) -> DepthPicture {
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        let (w, h, stride) = (CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels), CVPixelBufferGetBytesPerRow(pixels))
        return DepthPicture(time: time, width: w, height: h, meters: distances(CVPixelBufferGetBaseAddress(pixels)!, width: w, height: h, rowBytes: stride))
    }

    /// How the phone moved, from first to last.
    public func motion() throws -> [MotionSample] { try items(CaptureKeys.motion).flatMap { MotionSample.decode($0) }.sorted { $0.time < $1.time } }

    private static let followed = Mutex<[String: [PoseSample]]>([:])

    /// Whether these tell where the phone was nearly all the time, and how large things are if LiDAR ran
    static func areWhole(_ poses: [PoseSample], hasDepth: Bool) -> Bool {
        guard let first = poses.first, let last = poses.last, last.time > first.time else { return false }
        let missed = zip(poses, poses.dropFirst()).reduce(0) { $0 + ($1.1.time - $1.0.time > 0.075 ? $1.1.time - $1.0.time : 0) }
        return missed < 0.05 * (last.time - first.time) && (!hasDepth || last.perMeter > 0)
    }

    /// Where the phone was, frame by frame, in meters if LiDAR told. Takes that don't tell, or where the phone couldn't keep up, are followed now, once, which takes about as long as
    /// reading them.
    func poses() throws -> [PoseSample] {
        let written = try writtenPoses()
        if Self.areWhole(written, hasDepth: depth != nil) { return PoseSample.even(written) }
        let changed = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let key = "\(url.standardizedFileURL.path) \(changed)"
        if let known = Self.followed.withLock({ $0[key] }) { return known }
        let motion = try motion(), lens = try lensSamples().filter { $0.lens == 0 && $0.focal != nil && $0.center != nil }
        guard !motion.isEmpty, !lens.isEmpty else { return PoseSample.even(written) }
        var tracker = PoseTracker(), found: [PoseSample] = [], isFirst = true
        let length = motion.last!.time, times = stride(from: 0.25, to: length, by: max(length / 400, 0.25)).map { CMTime(seconds: $0, preferredTimescale: 90_000) }
        var measured = try depths(at: times, tolerance: 0.02, isUpright: false).compactMap { $0 }[...]
        try read(videos[0], media: .video, as: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) { sample in
            guard let pixels = CMSampleBufferGetImageBuffer(sample) else { return true }
            defer { isFirst = false }
            if isFirst { return true } // It was taken before the time it has
            let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds, own = lens.last { $0.time <= time + 0.005 } ?? lens[0]
            if let pose = tracker.add(pixels, seconds: time, focal: own.focal!, center: own.center!, motion) { found.append(pose) }
            while let next = measured.first, next.time.seconds < time + 0.002 { tracker.compare(with: next, at: next.time.seconds); measured.removeFirst() }
            return true
        }
        if found.count < written.count { found = written }
        found = PoseSample.even(found)
        Self.followed.withLock { $0[key] = found }
        return found
    }

    /// Where the phone found itself to be while it filmed, as it is stored
    func writtenPoses() throws -> [PoseSample] { try items(CaptureKeys.pose).flatMap { PoseSample.decode($0) }.sorted { $0.time < $1.time } }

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
    private func read(_ id: CMPersistentTrackID, media: AVMediaType, as format: OSType? = nil, within range: CMTimeRange? = nil, _ body: (CMSampleBuffer) -> Bool) throws {
        let failure = GossamerError.scene("\(url.lastPathComponent) can't be read"), asset = AVURLAsset(url: url)
        nonisolated(unsafe) var track: AVAssetTrack?
        try Movie.wait { track = try await asset.loadTracks(withMediaType: media).first { $0.trackID == id } }
        guard let track, let reader = try? AVAssetReader(asset: asset) else { throw failure }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: format.map { [kCVPixelBufferPixelFormatTypeKey as String: $0] })
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw failure }
        reader.add(output)
        if let range { reader.timeRange = range }
        guard reader.startReading() else { throw failure }
        while let sample = output.copyNextSampleBuffer() {
            guard CMSampleBufferGetNumSamples(sample) > 0 else { continue }
            if autoreleasepool(invoking: { !body(sample) }) { reader.cancelReading(); return }
        }
        guard reader.status == .completed else { throw failure }
    }
}

extension DepthPicture {
    /// What LiDAR just measured, from half floats
    public init(_ pixels: CVPixelBuffer) { self = CaptureFile.picture(pixels, .zero) }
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
