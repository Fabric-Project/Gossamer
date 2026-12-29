#if os(macOS) // Only moving splats need it.
    import AVFoundation
    import Metal
    import Synchronization

    /// Frames of one movie, decoded before anybody asks. Holds a few that are ready, and decodes again once half of those are taken. So the
    /// decoder and the GPU work at the same time, and neither waits for the other unless it is slower.
    actor FrameQueue
    {
        /// Decoding blocks, so it stays on a thread of its own instead of one of Swift's few.
        private let thread = DispatchSerialQueue(label: "local.gossamer.frames", qos: .userInitiated)
        nonisolated var unownedExecutor: UnownedSerialExecutor { thread.asUnownedSerialExecutor() }

        private let info: PhotoInfo, times: [CMTime], capacity: Int, device: MTLDevice
        private let ready: CMBufferQueue
        private nonisolated(unsafe) var reader: AVAssetReader? // For `deinit`
        private var output: AVAssetReaderTrackOutput?
        private var current: CMSampleBuffer?, upcoming: CMSampleBuffer?
        /// Of `times`, how many were decoded
        private var decoded = 0
        private var isOpen = false, isFilling = false, failure: (any Error)?
        private var waiting: CheckedContinuation<Void, Never>?
        /// Frames that need turning, or a smaller range of brightness, come from `Movie` as images.
        private var images: [Frame]?

        /// The frames that show at `times`, which must not go back. `info` is any frame of this movie.
        init(_ info: PhotoInfo, at times: [CMTime], capacity: Int, device: MTLDevice) throws
        {
            self.info = info
            self.times = times
            self.capacity = max(capacity, 2)
            self.device = device
            ready = try CMBufferQueue(capacity: CMItemCount(max(capacity, 2)), handlers: .unsortedSampleBuffers)
        }

        deinit
        {
            reader?.cancelReading()
        }

        /// False if the frames come as images.
        var readsStraight: Bool { images == nil }

        /// Begins to decode.
        nonisolated func start()
        {
            Task { [weak self] in await self?.fill() }
        }

        /// The next frames, or fewer at the end.
        func next(_ count: Int) async throws -> [Frame]
        {
            var result: [Frame] = []
            while result.count < count
            {
                if let images, !images.isEmpty
                {
                    let some = images.prefix(count - result.count)
                    result += some
                    self.images!.removeFirst(some.count)
                }
                else if let sample = ready.dequeue()
                {
                    let sample = sample as! CMSampleBuffer
                    result.append(
                        Frame(
                            photo: try DecodedPhoto(CMSampleBufferGetImageBuffer(sample)!, device: device),
                            start: CMSampleBufferGetPresentationTimeStamp(sample).seconds))
                }
                else if let failure
                {
                    throw failure
                }
                else if decoded == times.count
                {
                    break
                }
                else
                {
                    start()
                    await withCheckedContinuation { waiting = $0 }
                }
            }
            if held <= capacity / 2, decoded < times.count
            {
                start()
            }
            return result
        }

        private var held: Int { Int(ready.bufferCount) + (images?.count ?? 0) }

        private func wake()
        {
            waiting?.resume()
            waiting = nil
        }

        private func fill() async
        {
            guard !isFilling, failure == nil else
            {
                return
            }
            isFilling = true
            defer {
                isFilling = false
                wake()
            }
            do
            {
                if images == nil
                {
                    try await Decoders.shared.use { try await self.fillStraight() }
                }
                // A decoder for these is up to `Movie`.
                while images != nil, held < capacity, decoded < times.count
                {
                    let some = times[decoded..<min(decoded + capacity - held, times.count)]
                    let info = info
                    let device = device
                    let new = try await Movie.read(info.url, track: info.track, Array(some)) { try DecodedPhoto($0, info, device: device) }
                    images! += new.map { Frame(photo: $0.value, start: $0.start) }
                    decoded += new.count
                    wake()
                }
            }
            catch
            {
                failure = error
            }
        }

        private func fillStraight() async throws
        {
            if !isOpen
            {
                isOpen = true
                if try await !open()
                {
                    images = []
                }
            }
            while images == nil, held < capacity, decoded < times.count
            {
                try Interruption.check()
                while let next = upcoming, CMSampleBufferGetPresentationTimeStamp(next) <= times[decoded]
                {
                    current = next
                    upcoming = try decodeNext()
                }
                guard let current, let pixels = CMSampleBufferGetImageBuffer(current), DecodedPhoto.canRead(pixels, info) else
                {
                    images = []
                    break
                }
                try ready.enqueue(current)
                decoded += 1
                wake()
                await Task.yield() // To whoever takes frames
            }
        }

        private func open() async throws -> Bool
        {
            let asset = AVURLAsset(url: info.url)
            guard let first = times.first, let last = times.last, let track = try await asset.loadTracks(withMediaType: .video).first(where: { [info] in
                    info.track == nil || $0.trackID == info.track
                }),
                try await track.load(.preferredTransform).isIdentity, let format = try await track.load(.formatDescriptions).first
            else
            {
                return false
            }
            let curve = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String
            guard curve != kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ as String,
                curve != kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG as String
            else
            {
                return false
            }
            let output = AVAssetReaderTrackOutput(
                track: track,
                outputSettings: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                    kCVPixelBufferMetalCompatibilityKey as String: true, kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
                ])
            output.alwaysCopiesSampleData = false
            let reader = try AVAssetReader(asset: asset)
            let margin = CMTime(value: 1, timescale: 5)
            guard reader.canAdd(output) else
            {
                return false
            }
            reader.add(output)
            reader.timeRange = CMTimeRange(start: max(first - margin, .zero), end: last + margin)
            guard reader.startReading() else
            {
                return false
            }
            self.reader = reader
            self.output = output
            upcoming = try decodeNext()
            return true
        }

        /// Nil at the end of the movie. If the decoder gave up before, the last frame would otherwise seem to go on for all that follow.
        private func decodeNext() throws -> CMSampleBuffer?
        {
            if let sample = output?.copyNextSampleBuffer()
            {
                return sample
            }
            guard reader?.status != .failed else
            {
                throw GossamerError.scene("\(info.url.lastPathComponent) can't be read to its end")
            }
            return nil
        }
    }
#endif
