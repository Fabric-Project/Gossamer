import Accelerate
import AVFoundation
import Metal
import simd

/// Movies of the same moment, from cameras that stand still.
public struct MovieSet: Sendable {
    /// What told when the movies start.
    public enum Clock: Sendable { case timecode, sound }

    public let movies: [URL]
    /// Seconds into each movie at which the last of them starts.
    public let starts: [Double]
    /// Seconds that each movie lasts.
    public let lengths: [Double]
    /// Seconds that all movies show.
    public let length: Double
    public let frameRates: [Double]
    public let clock: Clock

    private static let soundRate = 8000.0

    public init(_ movies: [URL]) throws {
        self.movies = movies
        let tracks = try concurrentMap(movies.count) { try Self.read(movies[$0]) }
        frameRates = tracks.map(\.frameRate)
        let heard = Self.align(tracks.map(\.sound)), codes = tracks.compactMap(\.timecode)
        let stated = codes.count == movies.count ? Self.fromLast(codes) : nil
        // Timecode is exact if the cameras' clocks were set together, and far off if not. Sound takes a few ms per meter.
        if let stated, heard.map({ zip($0, stated).allSatisfy { abs($0 - $1) < 0.05 } }) ?? true {
            (starts, clock) = (stated, .timecode)
        } else if let heard {
            (starts, clock) = (heard, .sound)
        } else {
            throw GossamerError.scene("Gossamer couldn't line up these movies in time. They need sound from the same moment, or matching timecode")
        }
        let length = zip(tracks, starts).map { $0.length - $1 }.min()!
        guard length > 0 else { throw GossamerError.scene("these movies don't show the same moment") }
        (self.length, lengths) = (length, tracks.map(\.length))
    }

    /// Turns the time of day at which each started into seconds until the last one did.
    private static func fromLast(_ times: [Double]) -> [Double] { let last = times.max()!; return times.map { last - $0 } }

    private struct Tracks { var length, frameRate: Double; var timecode: Double?; var sound: [Float] }

    private static func read(_ url: URL) throws -> Tracks {
        let failure = GossamerError.scene("\(url.lastPathComponent) can't be read"), asset = AVURLAsset(url: url)
        nonisolated(unsafe) var video: (length: CMTime, rate: Float)?, sounds: AVAssetTrack?, codes: [AVAssetTrack] = []
        try? Movie.wait {
            let all = try await asset.load(.tracks)
            for track in all where track.mediaType == .video && video == nil {
                video = (try await track.load(.timeRange).duration, try await track.load(.nominalFrameRate))
            }
            sounds = all.first { $0.mediaType == .audio }
            codes = all.filter { $0.mediaType == .timecode }
        }
        guard let video, video.rate > 0 else { throw failure }
        let code = codes.lazy.compactMap { timecode(asset, $0) }.first
        return Tracks(length: video.length.seconds, frameRate: Double(video.rate), timecode: code, sound: try sounds.map { try sound(asset, $0) } ?? [])
    }

    /// The time of day at which the movie starts, from its timecode track. Sony's own kind isn't one that macOS reads.
    private static func timecode(_ asset: AVAsset, _ track: AVAssetTrack) -> Double? {
        nonisolated(unsafe) var format: CMFormatDescription?
        try? Movie.wait { format = try await track.load(.formatDescriptions).first }
        guard let format, let reader = try? AVAssetReader(asset: asset) else { return nil }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        guard reader.canAdd(output) else { return nil }
        reader.add(output)
        guard reader.startReading() else { return nil }
        defer { reader.cancelReading() }
        while let sample = output.copyNextSampleBuffer() {
            guard let data = CMSampleBufferGetDataBuffer(sample), let bytes = try? data.dataBytes(), bytes.count >= 4 else { continue }
            let frames = bytes.prefix(4).reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
            return Double(frames) * CMTimeCodeFormatDescriptionGetFrameDuration(format).seconds
        }
        return nil
    }

    private static func sound(_ asset: AVAsset, _ track: AVAssetTrack) throws -> [Float] {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: soundRate, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])
        guard reader.canAdd(output) else { return [] }
        reader.add(output)
        guard reader.startReading() else { return [] }
        var samples: [Float] = []
        while let sample = output.copyNextSampleBuffer() {
            guard let bytes = try CMSampleBufferGetDataBuffer(sample)?.dataBytes() else { continue }
            if samples.isEmpty { // Sound may start later than the picture
                samples = [Float](repeating: 0, count: max(0, Int((CMSampleBufferGetPresentationTimeStamp(sample).seconds * soundRate).rounded())))
            }
            samples += bytes.withUnsafeBytes { p in (0..<p.count / 4).map { p.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) } }
        }
        return samples
    }

    /// Seconds into each recording at which the last one starts, or nil if they don't sound alike. Compares only the phases of all
    /// frequencies (GCC-PHAT), so that rooms and microphones matter little.
    static func align(_ sounds: [[Float]], rate: Double = soundRate) -> [Double]? {
        let n = sounds.count
        guard n > 1, sounds.allSatisfy({ $0.count > Int(rate / 2) }) else { return nil }
        let power = Int(ceil(log2(Double(2 * sounds.map(\.count).max()!)))), size = 1 << power
        guard let fft = vDSP.FFT(log2n: vDSP_Length(power), radix: .radix2, ofType: DSPSplitComplex.self) else { return nil }
        nonisolated(unsafe) let transform = fft
        let spectra = try! concurrentMap(n) { i -> [SIMD2<Float>] in
            var even = [Float](repeating: 0, count: size / 2), odd = even
            for (k, value) in sounds[i].enumerated() { if k & 1 == 0 { even[k / 2] = value } else { odd[k / 2] = value } }
            split(&even, &odd) { transform.forward(input: $0, output: &$0) }
            return zip(even, odd).map { SIMD2($0, $1) }
        }
        let pairs = (0..<n).flatMap { i in (i + 1..<n).map { (i, $0) } }
        let found = try! concurrentMap(pairs.count) { p -> (lag: Double, clarity: Float) in
            let (a, b) = (spectra[pairs[p].0], spectra[pairs[p].1])
            var x = [Float](repeating: 0, count: size / 2), y = x
            for k in 1..<size / 2 {
                let c = SIMD2(a[k].x * b[k].x + a[k].y * b[k].y, a[k].y * b[k].x - a[k].x * b[k].y), length = simd_length(c)
                if length > 0 { (x[k], y[k]) = (c.x / length, c.y / length) }
            }
            split(&x, &y) { transform.inverse(input: $0, output: &$0) }
            func value(_ i: Int) -> Float { let k = (i % size + size) % size; return k & 1 == 0 ? x[k / 2] : y[k / 2] }
            var best = 0
            for i in 1..<size where value(i) > value(best) { best = i }
            // Echoes follow closely, so they don't count as another answer.
            let near = Int(rate * 0.1)
            var second: Float = 1e-12
            for i in 0..<size { let d = abs(i - best); if min(d, size - d) > near { second = max(second, value(i)) } }
            return (Double(best > size / 2 ? best - size : best) / rate, value(best) / second)
        }
        // Lag is how much later the same sound comes in the first. Clearest pairs join first, then all of them have a say.
        var group = Array(0..<n), start = [Double](repeating: 0, count: n)
        for p in pairs.indices.sorted(by: { found[$0].clarity > found[$1].clarity }) where found[p].clarity > 1.5 {
            let (i, j) = pairs[p]
            guard group[i] != group[j] else { continue }
            let shift = start[i] - found[p].lag - start[j], old = group[j]
            for k in 0..<n where group[k] == old { group[k] = group[i]; start[k] += shift }
        }
        guard Set(group).count == 1 else { return nil }
        for _ in 0..<5 {
            start = (0..<n).map { i in
                let says = pairs.indices.filter { found[$0].clarity > 1.5 }.compactMap { p -> Double? in
                    pairs[p].0 == i ? start[pairs[p].1] + found[p].lag : pairs[p].1 == i ? start[pairs[p].0] - found[p].lag : nil
                }.filter { abs($0 - start[i]) < 0.05 }
                return (says.reduce(0, +) + start[i]) / Double(says.count + 1)
            }
        }
        let least = start.min()!
        return start.map { $0 - least }
    }

    private static func split(_ x: inout [Float], _ y: inout [Float], _ body: (inout DSPSplitComplex) -> Void) {
        x.withUnsafeMutableBufferPointer { x in y.withUnsafeMutableBufferPointer { y in
            var both = DSPSplitComplex(realp: x.baseAddress!, imagp: y.baseAddress!)
            body(&both)
        } }
    }

    // MARK: Frames

    /// The frame of each movie that shows a moment, in seconds since the last movie starts.
    public func stills(at seconds: Double) throws -> [PhotoInfo] {
        let sizes = try concurrentMap(movies.count) { i in
            let image = try Movie.frames(movies[i], [frameTime(i, seconds)], tolerance: .positiveInfinity)[0]
            return (image.width, image.height)
        }
        return movies.indices.map { PhotoInfo(movie: movies[$0], time: frameTime($0, seconds), width: sizes[$0].0, height: sizes[$0].1) }
    }

    /// The same movies at another moment.
    public func stills(at seconds: Double, like others: [PhotoInfo]) -> [PhotoInfo] {
        zip(movies.indices, others).map { PhotoInfo(movie: movies[$0], time: frameTime($0, seconds), width: $1.width, height: $1.height) }
    }

    /// The middle of a movie's nearest frame, so that rounding can't pick its neighbor
    func frameTime(_ movie: Int, _ seconds: Double) -> CMTime {
        CMTime(seconds: (((starts[movie] + seconds) * frameRates[movie]).rounded() + 0.5) / frameRates[movie], preferredTimescale: 600_000)
    }

    /// What a camera sees without whoever moves
    struct Room {
        var info: PhotoInfo, photo: DecodedPhoto
        /// 1 where somebody hides it nearly always
        var hidden: [UInt8]
        var hasPeople: Bool
    }

    /// Per pixel, the middle one of frames spread over the whole movie, without those that show people there.
    func emptyRooms(frames: Int = 40, people finder: People, device: MTLDevice) throws -> [Room] {
        try movies.indices.map { i in
            try autoreleasepool {
                let url = movies[i], step = (starts[i] + length) / Double(frames)
                let times = (0..<frames).map { CMTime(seconds: (Double($0) + 0.5) * step, preferredTimescale: 60000) }
                let images = try Movie.frames(url, times, tolerance: CMTime(seconds: step / 2, preferredTimescale: 60000))
                let info = PhotoInfo(movie: url, time: times[0], width: images[0].width, height: images[0].height)
                let decoded = try concurrentMap(images.count) { try DecodedPhoto(images[$0], info, device: device) }
                guard decoded.allSatisfy({ $0.pixels.length == decoded[0].pixels.length }), let result = device.makeBuffer(length: decoded[0].pixels.length, options: .storageModeShared)
                else { throw GossamerError.gpu("not enough memory for the movies") }
                let people = try finder.masks(decoded.map { ($0.pixels, $0.width, $0.height) })
                let hidden = People.remove(people, from: decoded.map(\.pixels))
                Self.median(decoded.map(\.pixels), into: result)
                return Room(info: info, photo: DecodedPhoto(pixels: result, width: info.width, height: info.height, space: decoded[0].space),
                            hidden: hidden, hasPeople: people.count { $0 != nil } * 2 > people.count)
            }
        }
    }

    /// What all cameras saw at `count` moments, spread evenly.
    func moments(_ count: Int, like rooms: [PhotoInfo], device: MTLDevice) throws -> [[DecodedPhoto]] {
        let check = Interruption.check
        let all = try concurrentMap(movies.count) { i in
            let times = (0..<count).map { frameTime(i, (Double($0) + 0.5) * length / Double(count)) }
            return try Interruption.$check.withValue(check) { try Movie.frames(movies[i], times) }.map { try DecodedPhoto($0, rooms[i], device: device) }
        }
        return (0..<count).map { k in all.map { $0[k] } }
    }

    static func median(_ inputs: [MTLBuffer], into result: MTLBuffer) {
        typealias Block = SIMD64<UInt8>
        let count = inputs.count, length = result.length, blocks = (length + 63) / 64, chunks = 64
        nonisolated(unsafe) let sources = inputs.map { UnsafeRawPointer($0.contents()) }, output = result.contents()
        DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
            withUnsafeTemporaryAllocation(of: Block.self, capacity: count) { values in
                for b in blocks * chunk / chunks..<blocks * (chunk + 1) / chunks {
                    let at = min(b * 64, length - 64) // The last one may overlap
                    for k in 0..<count { values[k] = sources[k].loadUnaligned(fromByteOffset: at, as: Block.self) }
                    // Sorts neighbors in turns, 64 values at once
                    for round in 0..<count {
                        for k in stride(from: round & 1, to: count - 1, by: 2) {
                            let (x, y) = (values[k], values[k + 1])
                            values[k] = simd_min(x, y)
                            values[k + 1] = simd_max(x, y)
                        }
                    }
                    output.storeBytes(of: values[count / 2], toByteOffset: at, as: Block.self)
                }
            }
        }
    }
}
