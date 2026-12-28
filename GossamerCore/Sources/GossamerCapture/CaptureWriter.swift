import AVFoundation
import GossamerCore

/// Writes what one phone sees and hears of a take into a movie, see docs/CAPTURE.md.
///
/// Frames go to the encoder as they come from the camera, without a copy. Not safe to use from several threads: everything belongs on the queue
/// where the camera delivers.
public final class CaptureWriter {
    public struct Setup {
        public var url: URL
        /// Its lenses tell the size of each video.
        public var info: CaptureInfo
        public var frameRate: Int
        /// Size of LiDAR's pictures, if there are any
        public var depth: CMVideoDimensions?
        public var hasSound: Bool
        /// How often to turn stored pixels a quarter clockwise to have them upright
        public var quarterTurns = 0
        /// What frames and sound are timed by: the session's `synchronizationClock`
        public var clock: CMClock
        /// Second 0 of the movie, by the clock of `hostNanoseconds`. May be in the past, if this phone joined late.
        public var start: Int64

        public init(url: URL, info: CaptureInfo, frameRate: Int, depth: CMVideoDimensions?, hasSound: Bool, clock: CMClock, start: Int64) {
            (self.url, self.info, self.frameRate, self.depth, self.hasSound, self.clock, self.start) = (url, info, frameRate, depth, hasSound, clock, start)
        }
    }

    public enum Failure: Error { case cannotWrite(String) }

    private final class Track {
        let input: AVAssetWriterInput
        /// Nothing before this belongs to the movie, or could go in anymore.
        var next: CMTime
        /// Everything until the end arrived
        var isDone = false
        init(_ input: AVAssetWriterInput, _ start: CMTime) { (self.input, next) = (input, start) }
    }

    private static let timescale: CMTimeScale = 90_000

    public let setup: Setup
    private let writer: AVAssetWriter
    private let start: CMTime
    private var stop: CMTime?
    private let videos: [Track], depth, sound: Track?, timecode, motion, lens, pose, clock: Track
    private let motionAdaptor, lensAdaptor, poseAdaptor, clockAdaptor: AVAssetWriterInputMetadataAdaptor
    private let timecodeFormat: CMTimeCodeFormatDescription
    private var depthFormat: CMVideoFormatDescription?, depthPool: CVPixelBufferPool?
    private var lastLens: [Int: LensSample] = [:]
    private var motions: [MotionSample] = []
    private var isFinishing = false
    /// Depth that is to be written, at most two seconds of it
    private var waiting: [CMSampleBuffer] = []
    private static let mostWaiting = 60
    /// Frames that the encoder was too busy for
    public private(set) var dropped = 0
    /// How many seconds have their timecode
    private var codes = 0
    public private(set) var frames = 0

    /// Gets everything ready, which takes a while. Do it before the take starts.
    public init(_ setup: Setup) throws {
        self.setup = setup
        writer = try AVAssetWriter(outputURL: setup.url, fileType: .mov)
        writer.movieTimeScale = Self.timescale
        writer.movieFragmentInterval = CMTime(value: 5, timescale: 1) // If the app dies, all but the last 5 s are saved.
        writer.metadata = try Self.metadata(setup.info)
        start = Self.time(setup.start, on: setup.clock)
        let writer = writer, start = start
        func add(_ input: AVAssetWriterInput) throws -> Track {
            input.expectsMediaDataInRealTime = true
            guard writer.canAdd(input) else { throw Failure.cannotWrite(input.mediaType.rawValue) }
            writer.add(input)
            return Track(input, start)
        }
        videos = try setup.info.lenses.enumerated().map { i, lens in
            let settings = Self.compression(lens.width, lens.height, setup.frameRate)
            guard writer.canApply(outputSettings: settings, forMediaType: .video) else { throw Failure.cannotWrite("\(lens.width) x \(lens.height) video") }
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            (input.transform, input.mediaTimeScale, input.marksOutputTrackAsEnabled) = (Self.upright(setup.quarterTurns, lens.width, lens.height), Self.timescale, i == 0)
            return try add(input)
        }
        depth = try setup.depth.map { size in
            var format: CMVideoFormatDescription?
            CMVideoFormatDescriptionCreate(allocator: nil, codecType: kCVPixelFormatType_DepthFloat16, width: size.width, height: size.height, extensions: nil, formatDescriptionOut: &format)
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: format)
            (input.transform, input.mediaTimeScale, input.marksOutputTrackAsEnabled) = (Self.upright(setup.quarterTurns, Int(size.width), Int(size.height)), Self.timescale, false)
            return try add(input)
        }
        sound = try setup.hasSound ? add(AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])) : nil
        var code: CMTimeCodeFormatDescription?
        CMTimeCodeFormatDescriptionCreate(allocator: nil, timeCodeFormatType: kCMTimeCodeFormatType_TimeCode32, frameDuration: CMTime(value: 1, timescale: CaptureKeys.timecodeRate),
                                          frameQuanta: UInt32(CaptureKeys.timecodeRate), flags: kCMTimeCodeFlag_24HourMax, extensions: nil, formatDescriptionOut: &code)
        guard let code else { throw Failure.cannotWrite("timecode") }
        timecodeFormat = code
        timecode = try add(AVAssetWriterInput(mediaType: .timecode, outputSettings: nil, sourceFormatHint: code))
        videos[0].input.addTrackAssociation(withTrackOf: timecode.input, type: AVAssetTrack.AssociationType.timecode.rawValue)
        func metadata(_ key: String) throws -> (Track, AVAssetWriterInputMetadataAdaptor) {
            var format: CMMetadataFormatDescription?
            CMMetadataFormatDescriptionCreateWithMetadataSpecifications(allocator: nil, metadataType: kCMMetadataFormatType_Boxed, metadataSpecifications: [
                [kCMMetadataFormatDescriptionMetadataSpecificationKey_Identifier: key, kCMMetadataFormatDescriptionMetadataSpecificationKey_DataType: kCMMetadataBaseDataType_RawData]
            ] as CFArray, formatDescriptionOut: &format)
            let input = AVAssetWriterInput(mediaType: .metadata, outputSettings: nil, sourceFormatHint: format), adaptor = AVAssetWriterInputMetadataAdaptor(assetWriterInput: input)
            return (try add(input), adaptor)
        }
        (motion, motionAdaptor) = try metadata(CaptureKeys.motion)
        (lens, lensAdaptor) = try metadata(CaptureKeys.lens)
        (pose, poseAdaptor) = try metadata(CaptureKeys.pose)
        (clock, clockAdaptor) = try metadata(CaptureKeys.clock)
        guard writer.startWriting() else { throw writer.error ?? Failure.cannotWrite(setup.url.lastPathComponent) }
        writer.startSession(atSourceTime: start)
        addTimecode(until: start)
    }

    /// A writer that is ready before its movie starts. If that moment has passed, because the phone joined late or was slow, the movie starts later:
    /// one whose first seconds are missing from only some tracks may not be saved at all.
    public static func ready(_ setup: Setup, now: () -> Int64 = hostNanoseconds) throws -> CaptureWriter {
        var setup = setup
        for isLast in [false, false, true] {
            let late = now() - setup.start
            if late > 0 {
                let shift = late + 100_000_000
                setup.start += shift
                setup.info.start += shift
                setup.info.date += Double(shift) / 1e9
            }
            let writer = try CaptureWriter(setup)
            if isLast || now() - setup.start < 200_000_000 { return writer }
            writer.cancel() // It took so long that the movie would have begun without it. The next one is faster.
            try? FileManager.default.removeItem(at: setup.url)
        }
        fatalError("The last one is always returned.")
    }

    /// Writes a tiny movie and throws it away. The first one makes the system load its encoder, which may take seconds, and stops everything meanwhile if a
    /// debugger is attached. Better before a take than in it.
    public static func warmUp(width: Int = 1920, height: Int = 1440) async {
        let url = FileManager.default.temporaryDirectory.appending(path: "warm-up-\(UUID().uuidString).mov"), start = hostNanoseconds()
        defer { try? FileManager.default.removeItem(at: url) }
        let lenses = [CaptureInfo.LensName.wide, .telephoto].map { CaptureInfo.Lens(name: $0, width: width, height: height) }
        let info = CaptureInfo(take: UUID(), phone: UUID(), phoneName: "", model: "", isMain: true, start: start, clockError: 0, date: Date(), lenses: lenses)
        let size = CMVideoDimensions(width: 320, height: 240)
        guard let writer = try? CaptureWriter(.init(url: url, info: info, frameRate: 30, depth: size, hasSound: false, clock: CMClockGetHostTimeClock(), start: start)),
              let picture = blank(width, height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange), let depth = blank(320, 240, kCVPixelFormatType_DepthFloat16) else { return }
        var format: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: picture, formatDescriptionOut: &format)
        guard let format else { return }
        for k in 0..<3 {
            let host = start + Int64(k) * 33_333_333, time = CMTime(value: host, timescale: 1_000_000_000)
            var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: time, decodeTimeStamp: .invalid), sample: CMSampleBuffer?
            CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: picture, formatDescription: format, sampleTiming: &timing, sampleBufferOut: &sample)
            if let sample { for i in 0..<2 { writer.addVideo(sample, lens: i) } }
            writer.addDepth(depth, at: time)
            writer.addLens(LensSample(time: 0, lens: 0), at: time)
            writer.addClock(shared: host, error: 0, at: host)
        }
        writer.end(at: start + 100_000_000)
        await withCheckedContinuation { next in writer.finish { _ in next.resume() } }
    }

    private static func blank(_ width: Int, _ height: Int, _ format: OSType) -> CVPixelBuffer? {
        var pixels: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, format, [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &pixels)
        return pixels
    }

    private static func upright(_ turns: Int, _ width: Int, _ height: Int) -> CGAffineTransform {
        let (w, h) = (CGFloat(width), CGFloat(height))
        return switch (turns % 4 + 4) % 4 {
        case 1: CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
        case 2: CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
        case 3: CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
        default: .identity
        }
    }

    /// A time of the host's clock on another one
    private static func time(_ host: Int64, on clock: CMClock) -> CMTime {
        CMSyncConvertTime(CMTime(value: host, timescale: 1_000_000_000), from: CMClockGetHostTimeClock(), to: clock)
    }

    private static func compression(_ width: Int, _ height: Int, _ rate: Int) -> [String: Any] {
        [AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
         AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                     AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2],
         AVVideoCompressionPropertiesKey: [
            // About three times what the Camera app uses: training sees single frames, not motion.
            AVVideoAverageBitRateKey: Int(Double(width * height * rate) * 0.4),
            AVVideoExpectedSourceFrameRateKey: rate,
            // Reordering would hold on to the camera's buffers for longer.
            AVVideoAllowFrameReorderingKey: false,
            AVVideoMaxKeyFrameIntervalDurationKey: 1] as [String: Any]]
    }

    private static func metadata(_ info: CaptureInfo) throws -> [AVMetadataItem] {
        func item(_ id: AVMetadataIdentifier, _ value: String) -> AVMetadataItem {
            let item = AVMutableMetadataItem()
            (item.identifier, item.value, item.dataType) = (id, value as NSString, kCMMetadataBaseDataType_UTF8 as String)
            return item
        }
        let text = String(decoding: try JSONEncoder().encode(info), as: UTF8.self)
        return [item(AVMetadataIdentifier(CaptureKeys.info), text), item(.quickTimeMetadataMake, "Apple"), item(.quickTimeMetadataModel, info.model),
                item(.quickTimeMetadataSoftware, "Gossamer Capture"), item(.quickTimeMetadataCreationDate, ISO8601DateFormatter().string(from: info.date))]
    }

    /// Seconds into the movie, for what is timed by the host's clock
    public func seconds(_ host: Int64) -> Double { (Self.time(host, on: setup.clock) - start).seconds }

    /// The same for what the cameras deliver
    public func seconds(at time: CMTime) -> Double { (time - start).seconds }

    // MARK: While recording

    /// The movie ends here, by the clock of `hostNanoseconds`. Frames until then may still arrive.
    public func end(at host: Int64) { stop = max(Self.time(host, on: setup.clock), start) }

    /// How far each track got, for the log
    var summary: String {
        let all: [(String, Track?)] = videos.enumerated().map { ("video \($0)", $1) } + [("depth", depth), ("sound", sound), ("timecode", timecode), ("motion", motion), ("lens", lens), ("pose", pose), ("clock", clock)]
        return "status \(writer.status.rawValue), \(frames) frames, \(dropped) dropped, " + all.compactMap { name, track in track.map { String(format: "\(name) %.3f s", ($0.next - start).seconds) } }.joined(separator: ", ")
            + (writer.error.map { ", " + CaptureLog.describe($0) } ?? "")
    }

    /// Whether everything until the end arrived
    public var isComplete: Bool { stop != nil && waiting.isEmpty && videos.allSatisfy(\.isDone) && depth?.isDone ?? true && sound?.isDone ?? true }
    public var error: (any Error)? { writer.status == .failed ? writer.error : nil }

    /// Until when a frame is what a camera sees. The one that is on when the take starts belongs to it: without it, the movie would start with nothing.
    private func until(_ time: CMTime, rate: Int) -> CMTime { time + CMTime(value: CMTimeValue(Self.timescale) / CMTimeValue(rate), timescale: Self.timescale) }

    /// Whether a sample of this time belongs to the movie, and there is room for it
    private func takes(_ track: Track, _ from: CMTime, _ to: CMTime? = nil, waits: Bool = false) -> Bool {
        if let stop, from >= stop { track.isDone = true; return false }
        guard !isFinishing, writer.status == .writing, from >= track.next || to.map({ $0 > start && track.next == start }) ?? false else { return false }
        guard waits || track.input.isReadyForMoreMediaData else { dropped += 1; return false }
        return true
    }

    public func addVideo(_ sample: CMSampleBuffer, lens i: Int) {
        writeDepth() // It may have waited
        let time = CMSampleBufferGetPresentationTimeStamp(sample)
        guard takes(videos[i], time, until(time, rate: setup.frameRate)), videos[i].input.append(sample) else { return }
        videos[i].next = time + CMTime(value: 1, timescale: Self.timescale)
        if i == 0 { frames += 1; addTimecode(until: time); endQuiet(before: time) }
    }

    public func addDepth(_ pixels: CVPixelBuffer, at time: CMTime) {
        guard let depth, takes(depth, time, until(time, rate: min(setup.frameRate, 30)), waits: true) else { return }
        let pixels = copy(pixels) ?? pixels
        if depthFormat.map({ !CMVideoFormatDescriptionMatchesImageBuffer($0, imageBuffer: pixels) }) ?? true {
            CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pixels, formatDescriptionOut: &depthFormat)
        }
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: time, decodeTimeStamp: .invalid), sample: CMSampleBuffer?
        guard let depthFormat else { return }
        CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: pixels, formatDescription: depthFormat, sampleTiming: &timing, sampleBufferOut: &sample)
        guard let sample else { return }
        if waiting.count == Self.mostWaiting { waiting.removeFirst(); dropped += 1 }
        waiting.append(sample)
        depth.next = time + CMTime(value: 1, timescale: Self.timescale)
        writeDepth()
    }

    /// While the writer puts the movie on disk, it takes nothing for a moment. Encoded video is small enough not to notice, but depth is not.
    private func writeDepth() {
        guard let depth, !isFinishing, writer.status == .writing else { return }
        while !waiting.isEmpty, depth.input.isReadyForMoreMediaData { if !depth.input.append(waiting.removeFirst()) { return } }
    }

    /// Depth isn't encoded, so the writer would hold on to LiDAR's own few buffers until it writes them down. A copy is only 150 KB.
    private func copy(_ source: CVPixelBuffer) -> CVPixelBuffer? {
        let (w, h) = (CVPixelBufferGetWidth(source), CVPixelBufferGetHeight(source))
        if depthPool == nil {
            CVPixelBufferPoolCreate(nil, nil, [kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h, kCVPixelBufferPixelFormatTypeKey: CVPixelBufferGetPixelFormatType(source),
                                               kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &depthPool)
        }
        var result: CVPixelBuffer?
        guard let depthPool, CVPixelBufferPoolCreatePixelBuffer(nil, depthPool, &result) == kCVReturnSuccess, let result else { return nil }
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(result, [])
        defer { CVPixelBufferUnlockBaseAddress(result, []); CVPixelBufferUnlockBaseAddress(source, .readOnly) }
        guard let from = CVPixelBufferGetBaseAddress(source), let to = CVPixelBufferGetBaseAddress(result) else { return nil }
        let (a, b) = (CVPixelBufferGetBytesPerRow(source), CVPixelBufferGetBytesPerRow(result))
        for y in 0..<h { memcpy(to + y * b, from + y * a, min(a, b)) }
        return result
    }

    public func addSound(_ sample: CMSampleBuffer) {
        let time = CMSampleBufferGetPresentationTimeStamp(sample)
        guard let sound, takes(sound, time, time + CMSampleBufferGetDuration(sample)) else { return }
        // The writer cuts off what is before the start.
        if sound.input.append(sample) { sound.next = max(time + CMSampleBufferGetDuration(sample), start) - CMTime(value: 10, timescale: Self.timescale) }
    }

    /// `time` is ignored: it follows from `host`. Handed on in groups of 10.
    public func addMotion(_ sample: MotionSample, at host: Int64) {
        var sample = sample
        sample.time = seconds(host)
        guard sample.time >= 0, sample.time > motions.last?.time ?? -1 else { return }
        motions.append(sample)
        if motions.count >= 10 { flushMotion() }
    }

    private func flushMotion() {
        defer { motions = [] }
        if let first = motions.first { add(MotionSample.encode(motions), CaptureKeys.motion, first.time, motion, motionAdaptor) }
    }

    /// Where the phone was. Its time is in seconds of the movie.
    public func addPose(_ sample: PoseSample) {
        guard sample.time >= 0 else { return }
        add(PoseSample.encode([sample]), CaptureKeys.pose, sample.time, pose, poseAdaptor)
    }

    /// Only written down if it changed. `at` is a time of the camera's.
    public func addLens(_ sample: LensSample, at time: CMTime) {
        var sample = sample
        sample.time = (time - start).seconds
        guard sample.time >= 0, lastLens[sample.lens].map({ sample.differs(from: $0) }) ?? true, let data = try? JSONEncoder().encode([sample]) else { return }
        if add(data, CaptureKeys.lens, sample.time, lens, lensAdaptor) { lastLens[sample.lens] = sample }
    }

    /// What the shared clock said when this phone's said `host`
    public func addClock(shared: Int64, error: Int64, at host: Int64) {
        let sample = ClockSample(time: seconds(host), shared: shared, error: error)
        guard sample.time >= 0, let data = try? JSONEncoder().encode([sample]) else { return }
        add(data, CaptureKeys.clock, sample.time, clock, clockAdaptor)
    }

    @discardableResult
    private func add(_ data: Data, _ key: String, _ seconds: Double, _ track: Track, _ adaptor: AVAssetWriterInputMetadataAdaptor) -> Bool {
        // Two samples may come at the same time, but not into one track.
        let time = max(start + CMTime(seconds: seconds, preferredTimescale: Self.timescale), track.next)
        guard stop.map({ time < $0 }) ?? true, !isFinishing, writer.status == .writing, track.input.isReadyForMoreMediaData else { return false }
        let item = AVMutableMetadataItem()
        (item.identifier, item.dataType, item.value) = (AVMetadataIdentifier(key), kCMMetadataBaseDataType_RawData as String, data as NSData)
        guard adaptor.append(AVTimedMetadataGroup(items: [item], timeRange: CMTimeRange(start: time, duration: .invalid))) else { return false }
        track.next = time + CMTime(value: 1, timescale: Self.timescale)
        return true
    }

    /// A sample lasts until the next one of its track, and the writer fails if that takes many seconds. So an empty one ends it.
    private func endQuiet(before time: CMTime) {
        for (track, adaptor) in [(motion, motionAdaptor), (lens, lensAdaptor), (pose, poseAdaptor), (clock, clockAdaptor)] where track.next > start && time - track.next > CMTime(value: 1, timescale: 1) {
            guard !isFinishing, writer.status == .writing, track.input.isReadyForMoreMediaData else { continue }
            if adaptor.append(AVTimedMetadataGroup(items: [], timeRange: CMTimeRange(start: time, duration: .invalid))) { track.next = time + CMTime(value: 1, timescale: Self.timescale) }
        }
    }

    // MARK: The end

    /// Closes the movie at the end that was set, or now. `done` gets the error if that failed.
    public func finish(_ done: @escaping @Sendable ((any Error)?) -> Void) {
        guard !isFinishing else { return }
        let end = stop ?? max(CMClockGetTime(setup.clock), start)
        flushMotion()
        writeDepth()
        dropped += waiting.count
        isFinishing = true
        guard writer.status == .writing else { done(writer.error ?? Failure.cannotWrite(setup.url.lastPathComponent)); return }
        for track in videos + [depth, sound, timecode, motion, lens, pose, clock].compactMap({ $0 }) { track.input.markAsFinished() }
        writer.endSession(atSourceTime: end)
        nonisolated(unsafe) let writer = writer
        writer.finishWriting { done(writer.status == .completed ? nil : writer.error ?? Failure.cannotWrite(writer.outputURL.lastPathComponent)) }
    }

    public func cancel() { isFinishing = true; writer.cancelWriting() }

    /// The time of day by the main phone, once for each second until `time`. One sample for the whole movie would do, but the writer fails if samples are
    /// longer than its fragments, or seconds older than those of other tracks.
    private func addTimecode(until time: CMTime) {
        while CMTime(value: CMTimeValue(codes), timescale: 1) + start <= time, timecode.input.isReadyForMoreMediaData { addTimecode(second: codes); codes += 1 }
    }

    private func addTimecode(second: Int) {
        var frame = UInt32(((setup.info.date.timeIntervalSince1970 + Double(second)).truncatingRemainder(dividingBy: 86400) * Double(CaptureKeys.timecodeRate)).rounded()).bigEndian
        var block: CMBlockBuffer?, sample: CMSampleBuffer?, size = 4
        guard CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: 4, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: 4,
                                                             flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &block) == noErr, let block else { return }
        CMBlockBufferReplaceDataBytes(with: &frame, blockBuffer: block, offsetIntoDestination: 0, dataLength: 4)
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 1), presentationTimeStamp: start + CMTime(value: CMTimeValue(second), timescale: 1), decodeTimeStamp: .invalid)
        CMSampleBufferCreateReady(allocator: nil, dataBuffer: block, formatDescription: timecodeFormat, sampleCount: 1, sampleTimingEntryCount: 1, sampleTimingArray: &timing,
                                  sampleSizeEntryCount: 1, sampleSizeArray: &size, sampleBufferOut: &sample)
        if let sample { timecode.input.append(sample) }
    }
}
