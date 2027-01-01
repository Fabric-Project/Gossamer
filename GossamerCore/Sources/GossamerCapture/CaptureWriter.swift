import AVFoundation
import GossamerCore

/// Writes what one phone sees and hears of a take into a movie, see docs/CAPTURE.md.
///
/// Frames go to the encoder as they come from the camera, without a copy. Not safe to use from several threads: everything belongs on the queue
/// where the camera delivers.
public final class CaptureWriter
{
    static let timescale: CMTimeScale = 90_000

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
    /// Sound that is to be written, and until when there is some in the movie
    private var waitingSound: [CMSampleBuffer] = []
    private var soundEnd: CMTime
    private static let mostWaitingSound = 200
    /// Frames that the encoder was too busy for
    public private(set) var dropped = 0
    /// Seconds of sound that never came, and are silent in the movie
    public private(set) var silence = 0.0
    /// How many seconds have their timecode
    private var codes = 0
    public private(set) var frames = 0

    /// Gets everything ready, which takes a while. Do it before the take starts.
    public init(_ setup: Setup) throws
    {
        self.setup = setup
        writer = try AVAssetWriter(outputURL: setup.url, fileType: .mov)
        writer.movieTimeScale = Self.timescale
        writer.movieFragmentInterval = CMTime(value: 5, timescale: 1) // If the app dies, all but the last 5 s are saved.
        writer.metadata = try Self.metadata(setup.info)
        start = Self.time(setup.start, on: setup.clock)
        soundEnd = start
        let (writer, start) = (writer, start)
        let add = { try Self.add($0, to: writer, from: start) }
        videos = try setup.info.lenses.indices.map { try add(Self.video(setup, lens: $0, writer)) }
        depth = try setup.depth.map { try add(Self.depth(setup, $0)) }
        sound = try setup.hasSound ? add(AVAssetWriterInput(mediaType: .audio, outputSettings: Self.soundSettings)) : nil
        timecodeFormat = try Self.timecode()
        timecode = try add(AVAssetWriterInput(mediaType: .timecode, outputSettings: nil, sourceFormatHint: timecodeFormat))
        videos[0].input.addTrackAssociation(withTrackOf: timecode.input, type: AVAssetTrack.AssociationType.timecode.rawValue)
        let texts = [CaptureKeys.motion, CaptureKeys.lens, CaptureKeys.pose, CaptureKeys.clock]
        let adaptors = texts.map { AVAssetWriterInputMetadataAdaptor(assetWriterInput: Self.metadata(track: $0)) }
        let tracks = try adaptors.map { try add($0.assetWriterInput) }
        (motion, lens, pose, clock) = (tracks[0], tracks[1], tracks[2], tracks[3])
        (motionAdaptor, lensAdaptor, poseAdaptor, clockAdaptor) = (adaptors[0], adaptors[1], adaptors[2], adaptors[3])
        guard writer.startWriting() else
        {
            throw writer.error ?? Failure.cannotWrite(setup.url.lastPathComponent)
        }
        writer.startSession(atSourceTime: start)
        addTimecode(until: start)
    }

    /// A writer that is ready before its movie starts. If that moment has passed, because the phone joined late or was slow, the movie starts later:
    /// one whose first seconds are missing from only some tracks may not be saved at all.
    public static func ready(_ setup: Setup, now: () -> Int64 = hostNanoseconds) throws -> CaptureWriter
    {
        var setup = setup
        for isLast in [false, false, true]
        {
            let late = now() - setup.start
            if late > 0
            {
                let shift = late + 100_000_000
                setup.start += shift
                setup.info.start += shift
                setup.info.date += Double(shift) / 1e9
            }
            let writer = try CaptureWriter(setup)
            if isLast || now() - setup.start < 200_000_000
            {
                return writer
            }
            writer.cancel() // It took so long that the movie would have begun without it. The next one is faster.
            try? FileManager.default.removeItem(at: setup.url)
        }
        fatalError("The last one is always returned.")
    }

    static func upright(_ turns: Int, _ width: Int, _ height: Int) -> CGAffineTransform
    {
        let w = CGFloat(width)
        let h = CGFloat(height)
        return
            switch (turns % 4 + 4) % 4
        {
        case 1: CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
        case 2: CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
        case 3: CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
        default: .identity
        }
    }

    /// A time of the host's clock on another one
    private static func time(_ host: Int64, on clock: CMClock) -> CMTime
    {
        CMSyncConvertTime(CMTime(value: host, timescale: 1_000_000_000), from: CMClockGetHostTimeClock(), to: clock)
    }

    static func compression(_ width: Int, _ height: Int, _ rate: Int) -> [String: Any]
    {
        [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
            ],
            AVVideoCompressionPropertiesKey: [
                // About six times what the Camera app uses: training sees single frames, not motion, and noise takes up many of the bits.
                AVVideoAverageBitRateKey: Int(Double(width * height * rate) * 0.8),
                AVVideoExpectedSourceFrameRateKey: rate,
                // Reordering would hold on to the camera's buffers for longer.
                AVVideoAllowFrameReorderingKey: false,
                AVVideoMaxKeyFrameIntervalDurationKey: 1
            ] as [String: Any]
        ]
    }

    private static func metadata(_ info: CaptureInfo) throws -> [AVMetadataItem]
    {
        func item(_ id: AVMetadataIdentifier, _ value: String) -> AVMetadataItem
        {
            let item = AVMutableMetadataItem()
            item.identifier = id
            item.value = value as NSString
            item.dataType = kCMMetadataBaseDataType_UTF8 as String
            return item
        }
        let text = String(decoding: try JSONEncoder().encode(info), as: UTF8.self)
        return [
            item(AVMetadataIdentifier(CaptureKeys.info), text), item(.quickTimeMetadataMake, "Apple"),
            item(.quickTimeMetadataModel, info.model),
            item(.quickTimeMetadataSoftware, "Gossamer Capture"),
            item(.quickTimeMetadataCreationDate, ISO8601DateFormatter().string(from: info.date))
        ]
    }

    /// Seconds into the movie, for what is timed by the host's clock
    public func seconds(_ host: Int64) -> Double
    {
        (Self.time(host, on: setup.clock) - start).seconds
    }

    /// The same for what the cameras deliver
    public func seconds(at time: CMTime) -> Double
    {
        (time - start).seconds
    }

    // MARK: While recording

    /// The movie ends here, by the clock of `hostNanoseconds`. Frames until then may still arrive.
    public func end(at host: Int64)
    {
        stop = max(Self.time(host, on: setup.clock), start)
    }

    /// How far each track got, for the log
    var summary: String
    {
        let all: [(String, Track?)] =
            videos.enumerated().map { ("video \($0)", $1) } + [
                ("depth", depth), ("sound", sound), ("timecode", timecode), ("motion", motion), ("lens", lens), ("pose", pose),
                ("clock", clock)
            ]
        return "status \(writer.status.rawValue), \(frames) frames, \(dropped) dropped, "
            + String(format: "%.0f ms of sound missing, ", silence * 1000)
            + all.compactMap { name, track in track.map { String(format: "\(name) %.3f s", ($0.next - start).seconds) } }.joined(
                separator: ", ")
            + (writer.error.map { ", " + CaptureLog.describe($0) } ?? "")
    }

    /// Whether everything until the end arrived
    public var isComplete: Bool
    {
        stop != nil && waiting.isEmpty && waitingSound.isEmpty && videos.allSatisfy(\.isDone) && depth?.isDone ?? true && sound?.isDone ?? true
    }
    /// Whether nothing that arrives now would be left out
    var hasRoom: Bool { (videos + [sound].compactMap { $0 }).allSatisfy(\.input.isReadyForMoreMediaData) }
    public var error: (any Error)? { writer.status == .failed ? writer.error : nil }

    /// Until when a frame is what a camera sees. The one that is on when the take starts belongs to it: without it, the movie would start with nothing.
    private func until(_ time: CMTime, rate: Int) -> CMTime
    {
        time + CMTime(value: CMTimeValue(Self.timescale) / CMTimeValue(rate), timescale: Self.timescale)
    }

    /// Whether a sample of this time belongs to the movie, and there is room for it
    private func takes(_ track: Track, _ from: CMTime, _ to: CMTime? = nil, waits: Bool = false) -> Bool
    {
        if let stop, from >= stop
        {
            track.isDone = true
            return false
        }
        guard !isFinishing, writer.status == .writing, from >= track.next || to.map({ $0 > start && track.next == start }) ?? false else
        {
            return false
        }
        guard waits || track.input.isReadyForMoreMediaData else
        {
            dropped += 1
            return false
        }
        return true
    }

    public func addVideo(_ sample: CMSampleBuffer, lens i: Int)
    {
        writeDepth() // It may have waited
        writeSound()
        let time = CMSampleBufferGetPresentationTimeStamp(sample)
        guard takes(videos[i], time, until(time, rate: setup.frameRate)), videos[i].input.append(sample) else
        {
            return
        }
        videos[i].next = time + CMTime(value: 1, timescale: Self.timescale)
        if i == 0
        {
            frames += 1
            addTimecode(until: time)
            endQuiet(before: time)
        }
    }

    public func addDepth(_ pixels: CVPixelBuffer, at time: CMTime)
    {
        guard let depth, takes(depth, time, until(time, rate: min(setup.frameRate, 30)), waits: true) else
        {
            return
        }
        let pixels = copy(pixels) ?? pixels
        if depthFormat.map({ !CMVideoFormatDescriptionMatchesImageBuffer($0, imageBuffer: pixels) }) ?? true
        {
            CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pixels, formatDescriptionOut: &depthFormat)
        }
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: time, decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        guard let depthFormat else
        {
            return
        }
        CMSampleBufferCreateReadyWithImageBuffer(
            allocator: nil, imageBuffer: pixels, formatDescription: depthFormat, sampleTiming: &timing, sampleBufferOut: &sample)
        guard let sample else
        {
            return
        }
        if waiting.count == Self.mostWaiting
        {
            waiting.removeFirst()
            dropped += 1
        }
        waiting.append(sample)
        depth.next = time + CMTime(value: 1, timescale: Self.timescale)
        writeDepth()
    }

    /// While the writer puts the movie on disk, it takes nothing for a moment. Encoded video is small enough not to notice, but depth is not.
    private func writeDepth()
    {
        guard let depth, !isFinishing, writer.status == .writing else
        {
            return
        }
        while !waiting.isEmpty, depth.input.isReadyForMoreMediaData
        {
            if !depth.input.append(waiting.removeFirst())
            {
                return
            }
        }
    }

    /// Depth isn't encoded, so the writer would hold on to LiDAR's own few buffers until it writes them down. A copy is only 150 KB.
    private func copy(_ source: CVPixelBuffer) -> CVPixelBuffer?
    {
        let w = CVPixelBufferGetWidth(source)
        let h = CVPixelBufferGetHeight(source)
        if depthPool == nil
        {
            CVPixelBufferPoolCreate(
                nil, nil,
                [
                    kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
                    kCVPixelBufferPixelFormatTypeKey: CVPixelBufferGetPixelFormatType(source),
                    kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary
                ] as CFDictionary, &depthPool)
        }
        var result: CVPixelBuffer?
        guard let depthPool, CVPixelBufferPoolCreatePixelBuffer(nil, depthPool, &result) == kCVReturnSuccess, let result else
        {
            return nil
        }
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(result, [])
        defer {
            CVPixelBufferUnlockBaseAddress(result, [])
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
        }
        guard let from = CVPixelBufferGetBaseAddress(source), let to = CVPixelBufferGetBaseAddress(result) else
        {
            return nil
        }
        let a = CVPixelBufferGetBytesPerRow(source)
        let b = CVPixelBufferGetBytesPerRow(result)
        for y in 0..<h
        {
            memcpy(to + y * b, from + y * a, min(a, b))
        }
        return result
    }

    public func addSound(_ sample: CMSampleBuffer)
    {
        let time = CMSampleBufferGetPresentationTimeStamp(sample)
        guard let sound, takes(sound, time, time + CMSampleBufferGetDuration(sample), waits: true) else
        {
            return
        }
        if waitingSound.count == Self.mostWaitingSound
        {
            waitingSound.removeFirst()
            dropped += 1
        }
        waitingSound.append(sample)
        sound.next = max(time + CMSampleBufferGetDuration(sample), start) - CMTime(value: 10, timescale: Self.timescale)
        writeSound()
    }

    /// Sound that the writer has no room for waits, like depth.
    private func writeSound()
    {
        guard let sound, !isFinishing, writer.status == .writing else
        {
            return
        }
        while let sample = waitingSound.first, sound.input.isReadyForMoreMediaData
        {
            let time = CMSampleBufferGetPresentationTimeStamp(sample)
            if let quiet = Self.silence(from: soundEnd, to: time, like: sample)
            {
                guard sound.input.append(quiet) else
                {
                    return
                }
                silence += CMSampleBufferGetDuration(quiet).seconds
                soundEnd = time
                continue // There may be no more room.
            }
            // The writer cuts off what is before the start.
            guard sound.input.append(waitingSound.removeFirst()) else
            {
                return
            }
            soundEnd = max(time + CMSampleBufferGetDuration(sample), start)
        }
    }

    /// `time` is ignored: it follows from `host`. Handed on in groups of 10.
    public func addMotion(_ sample: MotionSample, at host: Int64)
    {
        var sample = sample
        sample.time = seconds(host)
        guard sample.time >= 0, sample.time > motions.last?.time ?? -1 else
        {
            return
        }
        motions.append(sample)
        if motions.count >= 10
        {
            flushMotion()
        }
    }

    private func flushMotion()
    {
        defer { motions = [] }
        if let first = motions.first
        {
            add(MotionSample.encode(motions), CaptureKeys.motion, first.time, motion, motionAdaptor)
        }
    }

    /// Where the phone was. Its time is in seconds of the movie.
    public func addPose(_ sample: PoseSample)
    {
        guard sample.time >= 0 else
        {
            return
        }
        add(PoseSample.encode([sample]), CaptureKeys.pose, sample.time, pose, poseAdaptor)
    }

    /// Only written down if it changed. `at` is a time of the camera's.
    public func addLens(_ sample: LensSample, at time: CMTime)
    {
        var sample = sample
        sample.time = (time - start).seconds
        guard sample.time >= 0, lastLens[sample.lens].map({ sample.differs(from: $0) }) ?? true,
            let data = try? JSONEncoder().encode([sample])
        else
        {
            return
        }
        if add(data, CaptureKeys.lens, sample.time, lens, lensAdaptor)
        {
            lastLens[sample.lens] = sample
        }
    }

    /// What the shared clock said when this phone's said `host`
    public func addClock(shared: Int64, error: Int64, at host: Int64)
    {
        let sample = ClockSample(time: seconds(host), shared: shared, error: error)
        guard sample.time >= 0, let data = try? JSONEncoder().encode([sample]) else
        {
            return
        }
        add(data, CaptureKeys.clock, sample.time, clock, clockAdaptor)
    }

    @discardableResult
    private func add(_ data: Data, _ key: String, _ seconds: Double, _ track: Track, _ adaptor: AVAssetWriterInputMetadataAdaptor) -> Bool
    {
        // Two samples may come at the same time, but not into one track.
        let time = max(start + CMTime(seconds: seconds, preferredTimescale: Self.timescale), track.next)
        guard stop.map({ time < $0 }) ?? true, !isFinishing, writer.status == .writing, track.input.isReadyForMoreMediaData else
        {
            return false
        }
        let item = AVMutableMetadataItem()
        item.identifier = AVMetadataIdentifier(key)
        item.dataType = kCMMetadataBaseDataType_RawData as String
        item.value = data as NSData
        guard adaptor.append(AVTimedMetadataGroup(items: [item], timeRange: CMTimeRange(start: time, duration: .invalid))) else
        {
            return false
        }
        track.next = time + CMTime(value: 1, timescale: Self.timescale)
        return true
    }

    /// A sample lasts until the next one of its track, and the writer fails if that takes many seconds. So an empty one ends it.
    private func endQuiet(before time: CMTime)
    {
        for (track, adaptor) in [(motion, motionAdaptor), (lens, lensAdaptor), (pose, poseAdaptor), (clock, clockAdaptor)]
        where track.next > start && time - track.next > CMTime(value: 1, timescale: 1)
        {
            guard !isFinishing, writer.status == .writing, track.input.isReadyForMoreMediaData else
            {
                continue
            }
            if adaptor.append(AVTimedMetadataGroup(items: [], timeRange: CMTimeRange(start: time, duration: .invalid)))
            {
                track.next = time + CMTime(value: 1, timescale: Self.timescale)
            }
        }
    }

    // MARK: The end

    /// Closes the movie at the end that was set, or now. `done` gets the error if that failed.
    public func finish(_ done: @escaping @Sendable ((any Error)?) -> Void)
    {
        guard !isFinishing else
        {
            return
        }
        let end = stop ?? max(CMClockGetTime(setup.clock), start)
        flushMotion()
        writeDepth()
        writeSound()
        dropped += waiting.count + waitingSound.count
        isFinishing = true
        guard writer.status == .writing else
        {
            done(writer.error ?? Failure.cannotWrite(setup.url.lastPathComponent))
            return
        }
        for track in videos + [depth, sound, timecode, motion, lens, pose, clock].compactMap({ $0 })
        {
            track.input.markAsFinished()
        }
        writer.endSession(atSourceTime: end)
        nonisolated(unsafe) let writer = writer
        writer.finishWriting {
            done(writer.status == .completed ? nil : writer.error ?? Failure.cannotWrite(writer.outputURL.lastPathComponent))
        }
    }

    public func cancel()
    {
        isFinishing = true
        writer.cancelWriting()
    }

    /// The time of day by the main phone, once for each second until `time`. One sample for the whole movie would do, but the writer fails if samples are
    /// longer than its fragments, or seconds older than those of other tracks.
    private func addTimecode(until time: CMTime)
    {
        while CMTime(value: CMTimeValue(codes), timescale: 1) + start <= time, timecode.input.isReadyForMoreMediaData
        {
            addTimecode(second: codes)
            codes += 1
        }
    }

    private func addTimecode(second: Int)
    {
        var frame = UInt32(
            ((setup.info.date.timeIntervalSince1970 + Double(second)).truncatingRemainder(dividingBy: 86400)
                * Double(CaptureKeys.timecodeRate)).rounded()
        ).bigEndian
        var block: CMBlockBuffer?
        var sample: CMSampleBuffer?
        var size = 4
        guard
            CMBlockBufferCreateWithMemoryBlock(
                allocator: nil, memoryBlock: nil, blockLength: 4, blockAllocator: nil, customBlockSource: nil, offsetToData: 0,
                dataLength: 4,
                flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &block) == noErr, let block
        else
        {
            return
        }
        CMBlockBufferReplaceDataBytes(with: &frame, blockBuffer: block, offsetIntoDestination: 0, dataLength: 4)
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: 1), presentationTimeStamp: start + CMTime(value: CMTimeValue(second), timescale: 1),
            decodeTimeStamp: .invalid)
        CMSampleBufferCreateReady(
            allocator: nil, dataBuffer: block, formatDescription: timecodeFormat, sampleCount: 1, sampleTimingEntryCount: 1,
            sampleTimingArray: &timing,
            sampleSizeEntryCount: 1, sampleSizeArray: &size, sampleBufferOut: &sample)
        if let sample
        {
            timecode.input.append(sample)
        }
    }
}
