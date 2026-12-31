import AVFoundation
import Foundation
import Testing

@testable import GossamerCapture
@testable import GossamerCore

/// Writes a take as a phone would, in real time, and reads it back.
@Suite(.serialized) struct CaptureWriterTests
{
    static let size = (width: 640, height: 480), depthSize = CMVideoDimensions(width: 322, height: 240)

    /// The camera's surfaces: a gray level that tells the frame, and depth that differs in every pixel.
    static func picture(_ level: UInt8) -> CVPixelBuffer
    {
        var made: CVPixelBuffer?
        CVPixelBufferCreate(
            nil, size.width, size.height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
        CVPixelBufferLockBaseAddress(made!, [])
        memset(CVPixelBufferGetBaseAddressOfPlane(made!, 0), Int32(level), CVPixelBufferGetBytesPerRowOfPlane(made!, 0) * size.height)
        memset(CVPixelBufferGetBaseAddressOfPlane(made!, 1), 128, CVPixelBufferGetBytesPerRowOfPlane(made!, 1) * size.height / 2)
        CVPixelBufferUnlockBaseAddress(made!, [])
        return made!
    }
    static func meters(_ k: Int, _ x: Int, _ y: Int) -> Float16
    {
        x == 3 ? .nan : x == 4 ? 0 : Float16(0.3 + Float(x) * 0.011 + Float(y) * 0.002 + Float(k) * 0.01)
    }
    static func depth(_ k: Int) -> CVPixelBuffer
    {
        var made: CVPixelBuffer?
        let w = Int(depthSize.width)
        let h = Int(depthSize.height)
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_DepthFloat16, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
        CVPixelBufferLockBaseAddress(made!, [])
        for y in 0..<h
        {
            let row = (CVPixelBufferGetBaseAddress(made!)! + y * CVPixelBufferGetBytesPerRow(made!)).assumingMemoryBound(to: Float16.self)
            for x in 0..<w
            {
                row[x] = meters(k, x, y)
            }
        }
        CVPixelBufferUnlockBaseAddress(made!, [])
        return made!
    }
    static func sample(_ pixels: CVPixelBuffer, _ time: CMTime) -> CMSampleBuffer
    {
        var format: CMVideoFormatDescription?
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 30), presentationTimeStamp: time, decodeTimeStamp: .invalid)
        var made: CMSampleBuffer?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pixels, formatDescriptionOut: &format)
        CMSampleBufferCreateReadyWithImageBuffer(
            allocator: nil, imageBuffer: pixels, formatDescription: format!, sampleTiming: &timing, sampleBufferOut: &made)
        return made!
    }
    /// 1600 samples of a tone, a frame's worth
    static func sound(_ k: Int, _ time: CMTime) -> CMSampleBuffer
    {
        var about = AudioStreamBasicDescription(
            mSampleRate: 48000, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 2, mFramesPerPacket: 1, mBytesPerFrame: 2, mChannelsPerFrame: 1, mBitsPerChannel: 16, mReserved: 0)
        var format: CMAudioFormatDescription?
        var block: CMBlockBuffer?
        var made: CMSampleBuffer?
        CMAudioFormatDescriptionCreate(
            allocator: nil, asbd: &about, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil,
            formatDescriptionOut: &format)
        let values = (0..<1600).map { Int16(8000 * sin(Double(k * 1600 + $0) * 0.05)) }
        CMBlockBufferCreateWithMemoryBlock(
            allocator: nil, memoryBlock: nil, blockLength: 3200, blockAllocator: nil, customBlockSource: nil, offsetToData: 0,
            dataLength: 3200,
            flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &block)
        _ = values.withUnsafeBytes {
            CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block!, offsetIntoDestination: 0, dataLength: 3200)
        }
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            allocator: nil, dataBuffer: block!, formatDescription: format!, sampleCount: 1600, presentationTimeStamp: time,
            packetDescriptions: nil, sampleBufferOut: &made)
        return made!
    }

    static func pose(_ k: Int, _ seconds: Double) -> PoseSample
    {
        .init(
            time: seconds, turn: [0, 0, 0, 1], place: [Float(k), 2, -3], distance: 1.5, support: Int32(100 + k), stretch: 1, perMeter: 2.5)
    }

    /// Frames come 10 ms after each full 1/30 s of the take. From 0.2 s before it to 0.2 s after.
    static func write(seconds: Double, to url: URL, quarterTurns: Int = 0) async throws -> CaptureInfo
    {
        let start = hostNanoseconds() + 400_000_000
        let stop = start + Int64(seconds * 1e9)
        let host = CMClockGetHostTimeClock()
        var info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "Anna", model: "iPhone 16 Pro", isMain: false, start: 987_654_321_000,
            clockError: 700_000,
            date: Date(timeIntervalSince1970: 86400 * 20000 + 3600),
            lenses: [
                .init(name: .wide, width: size.width, height: size.height, focal: [500, 500], center: [320, 240]),
                .init(
                    name: .telephoto, width: size.width, height: size.height, focal: [1500, 1500], center: [320, 240],
                    fromFirst: [1, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 0])
            ])
        info.lenses[0].bendCenter = [321, 239]
        info.lenses[0].bend = [0, 0.01, 0.02]
        info.depthIsAbsolute = true
        var setup = CaptureWriter.Setup(url: url, info: info, frameRate: 30, depth: depthSize, hasSound: true, clock: host, start: start)
        setup.quarterTurns = quarterTurns
        let writer = try CaptureWriter(setup)
        writer.end(at: stop)
        let count = Int(seconds * 30)
        for k in -6..<count + 6
        {
            let at = start + Int64(Double(k) / 30 * 1e9) + 10_000_000
            while hostNanoseconds() < at || !writer.hasRoom // The encoder of a busy Mac may lag behind
            {
                try await Task.sleep(for: .milliseconds(1))
            }
            let time = CMTime(value: at, timescale: 1_000_000_000)
            writer.addVideo(sample(picture(UInt8(min(max(40 + k, 16), 235))), time), lens: 0)
            writer.addVideo(sample(picture(UInt8(min(max(100 + k, 16), 235))), time + CMTime(value: 3, timescale: 1000)), lens: 1)
            writer.addDepth(depth(k), at: time)
            writer.addSound(sound(k, time))
            for m in 0..<3
            {
                writer.addMotion(
                    .init(time: 0, turning: [Float(k), 0, 0], acceleration: .zero, gravity: [0, -1, 0], attitude: [0, 0, 0, 1]),
                    at: at + Int64(m) * 10_000_000)
            }
            writer.addLens(
                .init(time: 0, lens: 0, focal: [k < 10 ? 500 : 510, 500], center: [320, 240], exposure: 0.008, iso: 100), at: time)
            writer.addPose(pose(k, writer.seconds(at: time)))
            if k % 15 == 0
            {
                writer.addClock(shared: 987_654_321_000 + at - start, error: 500_000, at: at)
            }
        }
        #expect(writer.isComplete)
        #expect(writer.dropped == 0)
        let error = await withCheckedContinuation { next in writer.finish { next.resume(returning: $0) } }
        try #require(error == nil, "\(error!)")
        return info
    }

    @Test func aTakeSurvivesTheFile() async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        let info = try await Self.write(seconds: 2, to: url)
        let file = try #require(CaptureFile(url))
        #expect(file.info == info && file.videos.count == 2 && file.depth != nil)

        // Second 0 is the start of the take, though the first frame comes 10 ms later: until then, the one before it shows.
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        #expect(abs(try await asset.load(.duration).seconds - 2) < 0.002)
        for (track, (first, format)) in zip(
            tracks,
            [
                (0.010, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange), (0.013, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
                (0.010, kCVPixelFormatType_DepthFloat16)
            ])
        {
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: format])
            reader.add(output)
            reader.startReading()
            var times: [Double] = []
            while let sample = output.copyNextSampleBuffer()
            {
                if CMSampleBufferGetImageBuffer(sample) != nil
                {
                    times.append(CMSampleBufferGetPresentationTimeStamp(sample).seconds)
                }
            }
            times.sort()
            #expect(times.count == 61, "\(times.count)")
            #expect(
                times[0] <= 0 && zip(times.indices, times).dropFirst().allSatisfy { abs($1 - Double($0 - 1) / 30 - first) < 0.0002 },
                "\(times.prefix(3))")
        }
        // Other apps show the wide video only.
        var enabled: [Bool] = []
        for track in tracks
        {
            enabled.append(try await track.load(.isEnabled))
        }
        #expect(enabled == [true, false, false])

        // Depth is exact, and belongs to the frame of the same time.
        let depths = try file.depths(
            at: [CMTime(value: 1377, timescale: 1000), CMTime(value: 43, timescale: 1000), CMTime(value: 100, timescale: 1)],
            tolerance: 0.001)
        #expect(depths[2] == nil)
        for (found, k) in zip(depths, [41, 1])
        {
            let found = try #require(found)
            #expect(found.width == 322 && found.height == 240)
            for (i, value) in found.meters.enumerated()
            {
                let truth = Float(Self.meters(k, i % 322, i / 322))
                if truth > 0
                {
                    guard value == truth else
                    {
                        Issue.record("\(i): \(value), not \(truth)")
                        break
                    }
                }
                else
                {
                    #expect(value == .infinity)
                }
            }
        }

        let motion = try file.motion()
        #expect(motion.count >= 170 && motion.count <= 181, "\(motion.count)")
        #expect(zip(motion, motion.dropFirst()).allSatisfy { $0.time < $1.time } && motion[0].gravity == [0, -1, 0])
        #expect(abs(motion[0].time - 0) < 0.012 && abs(Double(motion[60].turning.x) / 30 + 0.01 - motion[60].time) < 0.025)
        let lenses = try file.lensSamples()
        #expect(lenses.count == 2 && lenses[1].focal?.x == 510, "\(lenses)")
        // One pose for each frame, exactly as it was
        let poses = try file.writtenPoses()
        #expect(poses.count == 60, "\(poses.count)")
        for (k, found) in poses.enumerated()
        {
            #expect(found == Self.pose(k, found.time) && abs(found.time - Double(k) / 30 - 0.01) < 1e-4, "\(found)")
        }
        let shared = try file.sharedTime()
        #expect(abs(shared.shared(1.5) - 987_654_321_000 - 1.5e9) < 20_000, "\(shared)")
    }

    /// What `MovieSet` reads to line up movies.
    @Test func timecodeTellsTheTimeOfDay() async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        _ = try await Self.write(seconds: 0.5, to: url)
        let asset = AVURLAsset(url: url)
        let track = try #require(try await asset.loadTracks(withMediaType: .timecode).first)
        let format = try #require(try await track.load(.formatDescriptions).first)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        reader.startReading()
        var seconds: Double?
        while let sample = output.copyNextSampleBuffer()
        {
            guard let bytes = try CMSampleBufferGetDataBuffer(sample)?.dataBytes(), bytes.count >= 4 else
            {
                continue
            }
            seconds =
                Double(bytes.prefix(4).reduce(UInt32(0)) { $0 << 8 | UInt32($1) })
                * CMTimeCodeFormatDescriptionGetFrameDuration(format).seconds
            break
        }
        #expect(seconds == 3600)
    }

    /// Depth has to turn the same way as the frames that macOS turns.
    @Test(arguments: 0...3) func depthTurnsWithTheVideo(turns: Int) async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        _ = try await Self.write(seconds: 0.5, to: url, quarterTurns: turns)
        let file = try #require(CaptureFile(url))
        let depth = try #require(try file.depths(at: [CMTime(value: 243, timescale: 1000)])[0])
        // The movie's own transform says where a stored corner lands.
        let tracks = try await AVURLAsset(url: url).loadTracks(withMediaType: .video)
        let track = try #require(tracks.last)
        let turn = try await track.load(.preferredTransform)
        let size = CGRect(x: 0, y: 0, width: 322, height: 240).applying(turn)
        #expect(size.origin == .zero && depth.width == Int(size.width) && depth.height == Int(size.height))
        for (x, y) in [(10, 20), (300, 5), (150, 230)]
        {
            let at = CGPoint(x: Double(x) + 0.5, y: Double(y) + 0.5).applying(turn)
            #expect(depth.meters[Int(at.y) * depth.width + Int(at.x)] == Float(Self.meters(7, x, y)))
        }
    }

    /// Longer than the writer's fragments. The phone may deny motion and the microphone, and be alone, and its lens may change only once.
    @Test func longTakesSurviveToo() async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        let start = hostNanoseconds() + 200_000_000
        defer { try? FileManager.default.removeItem(at: url) }
        let info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "Anna", model: "iPhone", isMain: true, start: start, clockError: 0,
            date: Date(timeIntervalSince1970: 7200),
            lenses: [.init(name: .wide, width: Self.size.width, height: Self.size.height)])
        let writer = try CaptureWriter(
            .init(
                url: url, info: info, frameRate: 10, depth: Self.depthSize, hasSound: false, clock: CMClockGetHostTimeClock(), start: start)
        )
        writer.end(at: start + 13_000_000_000)
        for k in 0...130
        {
            let at = start + Int64(k) * 100_000_000
            let time = CMTime(value: at, timescale: 1_000_000_000)
            while hostNanoseconds() < at
            {
                try await Task.sleep(for: .milliseconds(1))
            }
            writer.addVideo(Self.sample(Self.picture(100), time), lens: 0)
            writer.addDepth(Self.depth(k), at: time)
            writer.addLens(.init(time: 0, lens: 0, focal: [k < 120 ? 500 : 510, 500], center: [320, 240]), at: time)
        }
        let error = await withCheckedContinuation { next in writer.finish { next.resume(returning: $0) } }
        try #require(error == nil, "\(error!)")
        let file = try #require(CaptureFile(url))
        let asset = AVURLAsset(url: url)
        let codes = try await asset.loadTracks(withMediaType: .timecode)
        #expect(file.videos.count == 1 && writer.dropped == 0)
        let lenses = try file.lensSamples()
        #expect(lenses.count == 2 && abs(lenses[1].time - 12) < 0.01)
        let length = try await asset.load(.duration).seconds
        let code = try await codes[0].load(.timeRange)
        #expect(abs(length - 13) < 0.01 && code.start == .zero && abs(code.duration.seconds - 13) < 0.01, "\(length) \(code)")
        #expect(try file.depths(at: [CMTime(value: 125, timescale: 10)])[0] != nil)
    }

    /// Older phones lose some sound. What comes after must not move up, or it no longer matches the picture.
    @Test func lostSoundLeavesSilence() async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        let start = hostNanoseconds() + 200_000_000
        defer { try? FileManager.default.removeItem(at: url) }
        let info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "Anna", model: "iPhone", isMain: true, start: start, clockError: 0,
            date: Date(timeIntervalSince1970: 7200),
            lenses: [.init(name: .wide, width: Self.size.width, height: Self.size.height)])
        let writer = try CaptureWriter(
            .init(url: url, info: info, frameRate: 30, depth: nil, hasSound: true, clock: CMClockGetHostTimeClock(), start: start))
        writer.end(at: start + 2_000_000_000)
        for k in 0...61
        {
            let at = start + Int64(Double(k) / 30 * 1e9)
            while hostNanoseconds() < at || !writer.hasRoom
            {
                try await Task.sleep(for: .milliseconds(1))
            }
            let time = CMTime(value: at, timescale: 1_000_000_000)
            writer.addVideo(Self.sample(Self.picture(100), time), lens: 0)
            if k != 20, k != 21, k != 40
            {
                writer.addSound(Self.sound(k, time))
            }
        }
        let error = await withCheckedContinuation { next in writer.finish { next.resume(returning: $0) } }
        try #require(error == nil, "\(error!)")
        let heard = try await Self.heard(url)
        #expect(abs(heard.count - 96000) < 100, "\(heard.count) samples")
        #expect(abs(writer.silence - 0.1) < 0.001)
        for second in [0.2, 1.0, 1.8]
        { // The tone goes on as if nothing had been lost.
            let first = Int(second * 48000)
            let off = (0..<200).map { abs(Double(heard[first + $0]) - 8000 * sin(Double(first + $0) * 0.05)) }.max()!
            #expect(off < 1000, "\(off) at \(second) s")
        }
        #expect(heard[33000..<34000].allSatisfy { $0 == 0 })
    }

    private static func heard(_ url: URL) async throws -> [Int16]
    {
        let asset = AVURLAsset(url: url)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: try #require(try await asset.loadTracks(withMediaType: .audio).first), outputSettings: CaptureWriter.soundSettings)
        reader.add(output)
        #expect(reader.startReading())
        var heard: [Int16] = []
        while let sample = output.copyNextSampleBuffer()
        {
            guard let block = CMSampleBufferGetDataBuffer(sample) else
            {
                continue
            }
            var part = [Int16](repeating: 0, count: CMBlockBufferGetDataLength(block) / 2)
            CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: part.count * 2, destination: &part)
            heard += part
        }
        return heard
    }

    /// A camera or the microphone may stop, or never start. What the others see must be saved all the same.
    @Test(arguments: [0, 20]) func silentCamerasRuinNothing(frames: Int) async throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        let start = hostNanoseconds() + 200_000_000
        defer { try? FileManager.default.removeItem(at: url) }
        let lens = CaptureInfo.Lens(name: .wide, width: Self.size.width, height: Self.size.height)
        var second = lens
        second.name = .telephoto
        let info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "Anna", model: "iPhone", isMain: true, start: start, clockError: 0,
            date: Date(timeIntervalSince1970: 7200), lenses: [lens, second])
        let writer = try CaptureWriter(
            .init(
                url: url, info: info, frameRate: 30, depth: Self.depthSize, hasSound: true, clock: CMClockGetHostTimeClock(), start: start))
        writer.end(at: start + 9_000_000_000)
        for k in 0...270
        {
            let at = start + Int64(k) * 33_333_333
            let time = CMTime(value: at, timescale: 1_000_000_000)
            while hostNanoseconds() < at
            {
                try await Task.sleep(for: .milliseconds(1))
            }
            writer.addVideo(Self.sample(Self.picture(100), time), lens: 0)
            if k < frames
            {
                writer.addVideo(Self.sample(Self.picture(50), time), lens: 1)
            }
            writer.addDepth(Self.depth(k), at: time)
            writer.addLens(.init(time: 0, lens: 0, focal: [500 + Float(k), 500], center: [320, 240]), at: time)
        }
        let summary = writer.summary
        let error = await withCheckedContinuation { next in writer.finish { next.resume(returning: $0) } }
        try #require(error == nil, "\(error!) \(summary)")
        #expect(writer.dropped == 0 && writer.frames >= 268, "\(summary)")
        let length = try await AVURLAsset(url: url).load(.duration).seconds
        #expect(abs(length - 9) < 0.05, "\(length)")
        #expect(try #require(CaptureFile(url)).depths(at: [CMTime(value: 80, timescale: 10)])[0] != nil)
    }

    /// A phone may join late, or take long to get ready. Then its movie starts later, and says so.
    @Test func lateStartsMoveTheMovie() throws
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "take-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        let info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "Anna", model: "iPhone", isMain: true, start: 5_000_000_000, clockError: 0,
            date: Date(timeIntervalSince1970: 7200),
            lenses: [.init(name: .wide, width: Self.size.width, height: Self.size.height)])
        func setup(_ start: Int64) -> CaptureWriter.Setup
        {
            .init(url: url, info: info, frameRate: 30, depth: nil, hasSound: false, clock: CMClockGetHostTimeClock(), start: start)
        }
        // In time: nothing moves.
        let early = try CaptureWriter.ready(setup(20_000_000_000), now: { 10_000_000_000 })
        #expect(early.setup.start == 20_000_000_000 && early.setup.info == info)
        early.cancel()
        try? FileManager.default.removeItem(at: url)
        // The first try takes 11 s, as with a debugger, and the next one no time.
        var times: [Int64] = [10_000_000_000, 21_000_000_000, 21_000_000_000]
        let late = try CaptureWriter.ready(setup(10_500_000_000), now: { times.count > 1 ? times.removeFirst() : times[0] })
        #expect(late.setup.start == 21_100_000_000)
        #expect(
            late.setup.info.start - info.start == 10_600_000_000 && abs(late.setup.info.date.timeIntervalSince(info.date) - 10.6) < 1e-6)
        late.cancel()
    }

    @Test func warmingUpLeavesNothing() async
    {
        let folder = FileManager.default.temporaryDirectory
        func left() -> Int
        {
            ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).filter { $0.hasPrefix("warm-up") }.count
        }
        await CaptureWriter.warmUp(width: Self.size.width, height: Self.size.height)
        #expect(left() == 0)
    }

    @Test func otherMoviesAreNoCaptures()
    {
        #expect(CaptureFile(URL(fileURLWithPath: "/System/Library/none.mov")) == nil)
    }
}
