#if os(iOS)
    import AVFoundation
    import CoreMotion
    import Vision
    import GossamerCore

    /// Records what the cameras see during a take, along with sound, motion and the shared clock.
    public final class TakeRecorder: @unchecked Sendable
    { // Everything happens on the cameras' queue.
        private let cameras: CameraRig
        private let motion = CMMotionManager(), motionQueue = OperationQueue()
        private var writer: CaptureWriter?
        private var take: Rig.LocalTake?
        private var ticker: DispatchSourceTimer?
        /// By the shared clock, see `Rig.shared`
        private var shared: (@Sendable (Int64) -> (nanoseconds: Int64, error: Int64)?)?
        private var hasStarted = false
        private var latest: [Int: LensSample] = [:]
        /// Tells where the phone is. Nil if the GPU can't
        private let follower = TakeRecorder.makeFollower()
        /// How the phone was turned lately, in seconds of the movie
        private var turns: [MotionSample] = []
        /// When the last wide frame was taken, how long before that the latest depth was at most, and the tracker's last word on scale, for the log
        private var framed = 0.0, lateness = 0.0, scale: Float = 0
        private let showsDepth = Locked(false), painter = DispatchQueue(label: "graphics.fabric.gossamer.painter", qos: .userInitiated)
        private var isPainting = false, painted = 0.0
        /// What LiDAR sees, upright and clear where that is unknown, ten times a second while it is asked for. Called on another thread
        public var sawDepth: (@Sendable (CGImage) -> Void)?
        /// Where the phone is, frame by frame while recording. Called on the cameras' queue
        public var moved: (@Sendable (PoseSample) -> Void)?
        /// Called on the cameras' queue
        public var report: (@Sendable (Event) -> Void)?

        public init(_ cameras: CameraRig)
        {
            self.cameras = cameras
            motionQueue.underlyingQueue = cameras.queue
            cameras.queue.async { [self] in
                cameras.output = .init(
                    video: { [unowned self] in video($0, $1) }, depth: { [unowned self] in measured($0, $1) },
                    sound: { [unowned self] in writer?.addSound($0) })
            }
        }

        /// Nil if this phone can't tell where it is while it films. A Mac finds out later then.
        private static func makeFollower() -> PoseFollower?
        {
            do
            {
                return try MTLCreateSystemDefaultDevice().map { try PoseFollower(device: $0) }
            }
            catch
            {
                CaptureLog.note("no poses while filming: \(error)")
                return nil
            }
        }

        /// Has the system load what a take needs, so that it doesn't stop the cameras later. Do it before they start.
        public func warmUp() async
        {
            let begun = hostNanoseconds()
            motion.startDeviceMotionUpdates()
            await CaptureWriter.warmUp()
            motion.stopDeviceMotionUpdates()
            CaptureLog.note(String(format: "warmed up in %.2f s", Double(hostNanoseconds() - begun) / 1e9))
        }

        /// Gets ready for a take, or learns when it ends. `quarterTurns` turn stored pixels upright.
        public func follow(
            _ new: Rig.LocalTake, _ cameras: CameraRig.Description, _ phone: Phone, quarterTurns: Int, to folder: URL,
            shared: @escaping @Sendable (Int64) -> (nanoseconds: Int64, error: Int64)?
        )
        {
            self.cameras.queue.async { [self] in
                if let take, take.take.id == new.take.id
                {
                    self.take = new
                    if let stop = new.stop
                    {
                        end(at: stop)
                    }
                    return
                }
                guard take == nil, new.stop == nil else
                {
                    return
                } // Over before this phone heard of it
                do
                {
                    writer = try makeWriter(new, cameras, phone, quarterTurns, folder)
                    follower?.reset()
                    take = new
                    self.shared = shared
                    hasStarted = false
                    self.cameras.lock(within: Double(new.start - hostNanoseconds()) / 1e9 - 0.1)
                    startMotion()
                    startTicking()
                    report?(.armed)
                }
                catch
                {
                    CaptureLog.note("no take: " + CaptureLog.describe(error))
                    report?(.failed(CaptureLog.describe(error)))
                }
            }
        }

        private func makeWriter(
            _ new: Rig.LocalTake, _ cameras: CameraRig.Description, _ phone: Phone, _ quarterTurns: Int, _ folder: URL
        ) throws -> CaptureWriter
        {
            var info = CaptureInfo(
                take: new.take.id, phone: phone.id, phoneName: phone.name, model: phone.model, isMain: phone.isMain, start: new.take.start,
                clockError: new.error, date: new.take.date, lenses: known(cameras.lenses))
            info.depthIsAbsolute = self.cameras.depthIsAbsolute
            info.session = new.take.label?.session
            info.takeNumber = new.take.label?.number
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            var setup = CaptureWriter.Setup(
                url: TakeFileName(info: info, sharesName: phone.sharesName).freePlace(in: folder), info: info, frameRate: cameras.frameRate,
                depth: cameras.depth,
                hasSound: cameras.hasSound, clock: self.cameras.clock, start: new.start)
            setup.quarterTurns = quarterTurns
            let asked = hostNanoseconds()
            let made = try CaptureWriter.ready(setup)
            let took = Double(hostNanoseconds() - asked) / 1e6
            let late = Double(made.setup.start - new.start) / 1e6
            CaptureLog.note(String(format: "writer ready in %.0f ms, movie starts %.0f ms after the take", took, late))
            return made
        }

        /// With what cameras told about their lenses so far
        private func known(_ lenses: [CaptureInfo.Lens]) -> [CaptureInfo.Lens]
        {
            var lenses = lenses
            for i in lenses.indices
            {
                if let seen = latest[i], let focal = seen.focal
                {
                    lenses[i].focal = focal
                    lenses[i].center = seen.center
                }
            }
            if let bend = cameras.bend, !lenses.isEmpty
            {
                lenses[0].bendCenter = bend.center
                lenses[0].bend = bend.shares
            }
            return lenses
        }

        /// Ends the take now, whatever others do.
        public func stop()
        {
            cameras.queue.async { [self] in
                guard let take else
                {
                    return
                }
                end(at: min(take.stop ?? .max, hostNanoseconds()))
                finish()
            }
        }

        private func end(at stop: Int64)
        {
            writer?.end(at: stop)
            // Depth or sound may never come again, if they had a break just now.
            let id = take?.take.id
            let wait = max(stop - hostNanoseconds(), 0) + 500_000_000
            cameras.queue.asyncAfter(deadline: .now() + .nanoseconds(Int(wait))) { [self] in if take?.take.id == id { finish() } }
        }

        public func showDepth(_ shows: Bool)
        {
            showsDepth.withLock { $0 = shows }
        }

        private func measured(_ pixels: CVPixelBuffer, _ time: CMTime)
        {
            writer?.addDepth(pixels, at: time)
            if let writer, writer.seconds(at: time) >= 0
            {
                lateness = max(lateness, framed - time.seconds)
                follower?.measured(pixels, seconds: writer.seconds(at: time))
            }
            guard let sawDepth, !isPainting, time.seconds - painted > 0.09, showsDepth.withLock({ $0 }) else
            {
                return
            }
            isPainting = true
            painted = time.seconds
            let picture = DepthPicture(pixels) // A copy, for LiDAR needs its own back
            painter.async { [self] in
                if let image = picture.turned(1).image(isClear: true)
                {
                    sawDepth(image)
                } // The app itself stays upright.
                cameras.queue.async { self.isPainting = false }
            }
        }

        /// Finds out where the phone was, and writes that down.
        private func follow(_ sample: CMSampleBuffer, _ settings: LensSample, _ writer: CaptureWriter)
        {
            guard let follower, let pixels = CMSampleBufferGetImageBuffer(sample), let focal = settings.focal, let center = settings.center
            else
            {
                return
            }
            let time = CMSampleBufferGetPresentationTimeStamp(sample)
            let seconds = writer.seconds(at: time)
            guard seconds >= 0, let id = take?.take.id else
            {
                return
            }
            follower.follow(pixels, seconds: seconds, focal: focal, center: center, turns) { [weak self] pose in
                self?.cameras.queue.async {
                    guard let self, self.take?.take.id == id else
                    {
                        return
                    } // The take is over
                    self.writer?.addPose(pose)
                    self.scale = pose.perMeter
                    self.moved?(pose)
                }
            }
            framed = time.seconds
        }

        private var pairingHandler: (@Sendable (String) -> Void)?
        private var lastScan = -Double.infinity
        private var scanning = false

        public func scanPairingCodes(_ handler: (@Sendable (String) -> Void)?)
        {
            cameras.queue.async { [self] in pairingHandler = handler }
        }

        // Keep at most one preview frame off the camera queue. Never scan a take.
        private func scan(_ sample: CMSampleBuffer)
        {
            guard let pairingHandler, !scanning else { return }
            let timestamp = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            guard timestamp - lastScan >= 0.5, let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
            scanning = true
            lastScan = timestamp
            nonisolated(unsafe) let frame = pixels
            painter.async { [self] in
                defer { cameras.queue.async { self.scanning = false } }
                let request = VNDetectBarcodesRequest()
                request.symbologies = [.qr]
                let handler = VNImageRequestHandler(cvPixelBuffer: frame, options: [:])
                try? handler.perform([request])
                for observation in request.results ?? []
                {
                    if let text = observation.payloadStringValue, let code = ShootTransfer.scannedCode(text)
                    {
                        pairingHandler(code)
                        break
                    }
                }
            }
        }

        private func video(_ sample: CMSampleBuffer, _ lens: Int)
        {
            let settings = CameraRig.lens(of: sample, number: lens)
            latest[lens] = settings
            guard let writer else
            {
                if lens == 0 { scan(sample) }
                return
            }
            writer.addVideo(sample, lens: lens)
            writer.addLens(settings, at: CMSampleBufferGetPresentationTimeStamp(sample))
            if lens == 0
            {
                follow(sample, settings, writer)
            }
            if !hasStarted, writer.frames > 0
            {
                hasStarted = true
                report?(.recording)
            }
            if writer.isComplete || writer.error != nil
            {
                finish()
            }
        }

        private func finish()
        {
            guard let writer else
            {
                return
            }
            CaptureLog.note("ending the take: \(writer.summary)")
            let url = writer.setup.url
            let dropped = writer.dropped
            let isEmpty = writer.frames == 0
            CaptureLog.note(
                String(format: "poses know %.2f units per meter, depth came up to %.0f ms after its frame", scale, lateness * 1000))
            self.writer = nil
            take = nil
            shared = nil
            turns = []
            framed = 0
            lateness = 0
            scale = 0
            motion.stopDeviceMotionUpdates()
            ticker?.cancel()
            ticker = nil
            cameras.unlock()
            guard !isEmpty else
            {
                writer.cancel()
                try? FileManager.default.removeItem(at: url)
                report?(.failed(writer.error.map(CaptureLog.describe) ?? "The take ended before it began."))
                return
            }
            writer.finish { [report] error in
                CaptureLog.note("take ended: \(error.map(CaptureLog.describe) ?? "saved"), \(dropped) dropped")
                report?(error.map { .failed(CaptureLog.describe($0)) } ?? .saved(url, dropped: dropped))
            }
        }

        private func startMotion()
        {
            guard motion.isDeviceMotionAvailable else
            {
                return
            }
            motion.deviceMotionUpdateInterval = 0.01
            motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] found, _ in
                guard let self, let found, let writer else
                {
                    return
                }
                let r = found.rotationRate
                let a = found.userAcceleration
                let g = found.gravity
                let q = found.attitude.quaternion
                // Its times count from when the phone was switched on, like the host's clock.
                let host = Int64(found.timestamp * 1e9)
                let sample = MotionSample(
                    time: writer.seconds(host), turning: [Float(r.x), Float(r.y), Float(r.z)],
                    acceleration: [Float(a.x), Float(a.y), Float(a.z)],
                    gravity: [Float(g.x), Float(g.y), Float(g.z)], attitude: [Float(q.x), Float(q.y), Float(q.z), Float(q.w)])
                writer.addMotion(sample, at: host)
                turns.append(sample)
                if turns.count > 200
                {
                    turns.removeFirst(100)
                }
            }
        }

        private func startTicking()
        {
            let timer = DispatchSource.makeTimerSource(queue: cameras.queue)
            timer.schedule(deadline: .now(), repeating: .milliseconds(500), leeway: .milliseconds(20))
            timer.setEventHandler { [weak self] in
                guard let self else
                {
                    return
                }
                let now = hostNanoseconds()
                if let known = shared?(now)
                {
                    writer?.addClock(shared: known.nanoseconds, error: known.error, at: now)
                }
            }
            ticker = timer
            timer.resume()
        }
    }
#endif
