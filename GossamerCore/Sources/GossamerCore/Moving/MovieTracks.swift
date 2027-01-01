#if os(macOS) // Moving splats are only made on Macs.
    import AVFoundation

    /// What lines up a movie with others
    struct MovieTracks
    {
        let length, frameRate: Double
        /// That of its start
        let code: MovieTimecode?
        let sound: [Float]
        /// Which take of Gossamer Capture it belongs to
        let take: UUID?

        /// The time of day at which it starts, in seconds
        var timecode: Double? { code?.start }

        init(length: Double, frameRate: Double, code: MovieTimecode?, sound: [Float], take: UUID?)
        {
            self.length = length
            self.frameRate = frameRate
            self.code = code
            self.sound = sound
            self.take = take
        }

        /// Reading the sound takes longest, so it can be left out.
        init(_ url: URL, hears: Bool = true) throws
        {
            let failure = GossamerError.scene("\(url.lastPathComponent) can't be read")
            let asset = AVURLAsset(url: url)
            nonisolated(unsafe) var video: (length: CMTime, rate: Float)?
            nonisolated(unsafe) var sounds: AVAssetTrack?
            nonisolated(unsafe) var codes: [AVAssetTrack] = []
            try? Movie.wait {
                let all = try await asset.load(.tracks)
                for track in all where track.mediaType == .video && video == nil
                {
                    video = (try await track.load(.timeRange).duration, try await track.load(.nominalFrameRate))
                }
                sounds = all.first { $0.mediaType == .audio }
                codes = all.filter { $0.mediaType == .timecode }
            }
            guard let video, video.rate > 0 else
            {
                throw failure
            }
            length = video.length.seconds
            frameRate = Double(video.rate)
            code = codes.lazy.compactMap { Self.timecode(asset, $0, Double(video.rate)) }.first
            sound = try (hears ? sounds : nil).map { try Self.sound(asset, $0) } ?? []
            take = CaptureFile.known(url)?.info.take
        }

        /// Where the movie starts, from its timecode track. Sony's own kind isn't one that macOS reads.
        private static func timecode(_ asset: AVAsset, _ track: AVAssetTrack, _ videoRate: Double) -> MovieTimecode?
        {
            nonisolated(unsafe) var format: CMFormatDescription?
            try? Movie.wait { format = try await track.load(.formatDescriptions).first }
            guard let format, let reader = try? AVAssetReader(asset: asset) else
            {
                return nil
            }
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
            guard reader.canAdd(output) else
            {
                return nil
            }
            reader.add(output)
            guard reader.startReading() else
            {
                return nil
            }
            defer { reader.cancelReading() }
            while let sample = output.copyNextSampleBuffer()
            {
                guard let data = CMSampleBufferGetDataBuffer(sample), let bytes = try? data.dataBytes(), bytes.count >= 4 else
                {
                    continue
                }
                let frames = bytes.prefix(4).reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
                let frameDuration = CMTimeCodeFormatDescriptionGetFrameDuration(format)
                let isDrop = CMTimeCodeFormatDescriptionGetTimeCodeFlags(format) & kCMTimeCodeFlag_DropFrame != 0
                return MovieTimecode(
                    start: Double(frames) * frameDuration.seconds, frameDuration: frameDuration, isDrop: isDrop, videoRate: videoRate)
            }
            return nil
        }

        private static func sound(_ asset: AVAsset, _ track: AVAssetTrack) throws -> [Float]
        {
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(
                track: track,
                outputSettings: [
                    AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: SoundAligner.usualRate, AVNumberOfChannelsKey: 1,
                    AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
                    AVLinearPCMIsNonInterleaved: false
                ])
            guard reader.canAdd(output) else
            {
                return []
            }
            reader.add(output)
            guard reader.startReading() else
            {
                return []
            }
            var samples: [Float] = []
            while let sample = output.copyNextSampleBuffer()
            {
                guard let bytes = try CMSampleBufferGetDataBuffer(sample)?.dataBytes() else
                {
                    continue
                }
                if samples.isEmpty
                { // Sound may start later than the picture
                    samples = [Float](
                        repeating: 0,
                        count: max(0, Int((CMSampleBufferGetPresentationTimeStamp(sample).seconds * SoundAligner.usualRate).rounded())))
                }
                samples += bytes.withUnsafeBytes { p in (0..<p.count / 4).map { p.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) } }
            }
            return samples
        }
    }
#endif
