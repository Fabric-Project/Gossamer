#if os(iOS)
    import AVFoundation
    import GossamerCore
    import simd

    /// The phone's rear cameras, LiDAR and microphone in one session.
    ///
    /// Everything arrives on `queue`, in the surfaces that the camera filled. Whoever gets them must hand them on at once, for the camera has only a few.
    public final class CameraRig: NSObject, @unchecked Sendable
    { // The session is set up on `setup`, everything else happens on `queue`.
        public let queue = DispatchQueue(label: "graphics.fabric.gossamer.capture", qos: .userInteractive)
        /// Several cameras need a session that offers fewer picture sizes, so a camera on its own gets the ordinary one.
        public var session: AVCaptureSession { runsSeveral.withLock { $0 } ? multi ?? single : single }
        private let runsSeveral = Locked(true)
        private let single: AVCaptureSession, multi: AVCaptureMultiCamSession?
        /// Only used on `queue`
        public var output: Output?
        /// Something a person should know, or nil when it is over. `isOver` if the cameras stopped.
        public var trouble: (@Sendable (_ text: String?, _ isOver: Bool) -> Void)?
        /// One for each camera that runs. They show what comes from the camera without going through the app.
        ///
        /// Each session has its own, for iOS ends the app if one changes sessions before it has let go of the last.
        var previews: [AVCaptureVideoPreviewLayer] { session === single ? [singlePreview] : multiPreviews }
        private let singlePreview: AVCaptureVideoPreviewLayer, multiPreviews: [AVCaptureVideoPreviewLayer]

        private let setup = DispatchQueue(label: "graphics.fabric.gossamer.capture.setup", qos: .userInitiated)
        var videoOutputs: [AVCaptureVideoDataOutput] = []
        var depthOutput: AVCaptureDepthDataOutput?, soundOutput: AVCaptureAudioDataOutput?
        var synchronizer: AVCaptureDataOutputSynchronizer?
        var devices: [AVCaptureDevice] = []
        /// The sizes that each of `devices` could record
        var offered: [[PictureSize]] = []
        /// Only used on `queue`
        var watch = FrameWatch()
        /// How the wide lens bends the picture, and whether depth is absolute, as LiDAR's first depth told. Only used on `queue`
        var bend: (center: SIMD2<Float>, shares: [Float])?, depthIsAbsolute: Bool?
        /// Tells `quarterTurns` for the camera in use
        var readTurns: (() -> Int)?
        private var observers: [any NSObjectProtocol] = [], pressure: NSKeyValueObservation?

        static let types: [(CameraPlan.Kind, AVCaptureDevice.DeviceType)] = [
            (.lidar, .builtInLiDARDepthCamera), (.wide, .builtInWideAngleCamera), (.telephoto, .builtInTelephotoCamera),
            (.ultraWide, .builtInUltraWideCamera)
        ]

        public override init()
        {
            let single = AVCaptureSession()
            let multi = AVCaptureMultiCamSession.isMultiCamSupported ? AVCaptureMultiCamSession() : nil
            (self.single, self.multi) = (single, multi)
            singlePreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: single)
            multiPreviews = multi.map { session in (0..<2).map { _ in AVCaptureVideoPreviewLayer(sessionWithNoConnection: session) } } ?? []
            super.init()
            for preview in [singlePreview] + multiPreviews
            {
                preview.videoGravity = .resizeAspectFill
            }
        }

        /// What shows a camera, the main one or the second. All but the one in use are hidden.
        public func layers(isMain: Bool) -> [CALayer]
        {
            isMain ? multiPreviews.prefix(1) + [singlePreview] : Array(multiPreviews.dropFirst())
        }

        @MainActor func showPreviewsInUse()
        {
            singlePreview.isHidden = session !== single
            multiPreviews.forEach { $0.isHidden = session === single }
        }

        /// The clock by which everything that arrives is timed
        public var clock: CMClock { session.synchronizationClock ?? CMClockGetHostTimeClock() }

        /// Asks the person once, then remembers.
        public static func askForAccess() async -> (camera: Bool, microphone: Bool)
        {
            (await AVCaptureDevice.requestAccess(for: .video), await AVCaptureDevice.requestAccess(for: .audio))
        }

        /// How often a frame must be turned a quarter clockwise to be upright, as the phone is held now
        public var quarterTurns: Int
        {
            setup.sync { readTurns?() ?? 1 }
        }

        // MARK: Setting up

        /// Picks cameras and formats and starts them. Takes about a second.
        public func start(_ settings: RigSettings) async throws -> Description
        {
            guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else
            {
                throw Failure.notAllowed
            }
            let found = try await withCheckedThrowingContinuation { next in
                setup.async { [self] in next.resume(with: Result { try run(settings) }) }
            }
            await checkPreview()
            return found
        }

        private func run(_ settings: RigSettings) throws -> Description
        {
            let begun = Date()
            let found = try configure(settings)
            DispatchQueue.main.sync { connectPreviews() } // The main thread must never wait for `setup`.
            let ready = Date()
            if !session.isRunning
            {
                session.startRunning()
            }
            let times = (ready.timeIntervalSince(begun), Date().timeIntervalSince(ready))
            CaptureLog.note(String(format: "cameras set up in %.2f s, started in %.2f s: ", times.0, times.1) + "\(found)")
            for device in devices
            {
                let depth = device.activeDepthDataFormat.map { "\($0)" } ?? "none"
                let pressure = device.systemPressureState.level.rawValue
                CaptureLog.note("\(device.localizedName): \(device.activeFormat), depth \(depth), pressure \(pressure)")
            }
            return found
        }

        /// Changes to the session for one camera or for several, and leaves nothing running in the other.
        func useSession(forSeveral isSeveral: Bool)
        {
            guard session !== (isSeveral ? multi ?? single : single) else
            {
                return
            }
            session.beginConfiguration()
            disconnect()
            session.commitConfiguration()
            runsSeveral.withLock { $0 = isSeveral }
        }

        public func stop()
        {
            setup.async { [self] in session.stopRunning() }
        }

        func prepare(_ device: AVCaptureDevice, _ settings: RigSettings) throws
        {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            let longest = CMTime(value: 1, timescale: CMTimeScale(max(settings.shutter, settings.frameRate, 1))) // Longer than a frame would cost frames
            device.activeMaxExposureDuration = min(
                max(longest, device.activeFormat.minExposureDuration), device.activeFormat.maxExposureDuration)
            Self.follow(device)
        }

        private static func follow(_ device: AVCaptureDevice)
        {
            if device.isFocusModeSupported(.continuousAutoFocus)
            {
                device.focusMode = .continuousAutoFocus
            }
            if device.isExposureModeSupported(.continuousAutoExposure)
            {
                device.exposureMode = .continuousAutoExposure
            }
            if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance)
            {
                device.whiteBalanceMode = .continuousAutoWhiteBalance
            }
        }

        /// Keeps focus, exposure and white balance as they are, or lets them follow the scene again.
        public func lock(_ isLocked: Bool)
        {
            setup.async { [self] in
                for device in devices
                {
                    guard (try? device.lockForConfiguration()) != nil else
                    {
                        continue
                    }
                    defer { device.unlockForConfiguration() }
                    guard isLocked else
                    {
                        Self.follow(device)
                        continue
                    }
                    if device.isFocusModeSupported(.locked)
                    {
                        device.focusMode = .locked
                    }
                    if device.isExposureModeSupported(.locked)
                    {
                        device.exposureMode = .locked
                    }
                    if device.isWhiteBalanceModeSupported(.locked)
                    {
                        device.whiteBalanceMode = .locked
                    }
                }
            }
        }

        func describe(_ plan: CameraPlan, _ settings: RigSettings) -> Description
        {
            let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
            let lenses = zip([plan.first, plan.second].compactMap { $0 }, devices).enumerated().map { i, found in
                let (kind, device) = found
                let size = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
                var lens = CaptureInfo.Lens(name: CameraPlan.name(kind), width: Int(size.width), height: Int(size.height))
                // Until frames tell better
                lens.focal = SIMD2(repeating: Float(size.width) / 2 / tan(device.activeFormat.videoFieldOfView * .pi / 360))
                lens.center = SIMD2(Float(size.width), Float(size.height)) / 2
                // Only single cameras have a place, and LiDAR's is a pair whose pictures come from the wide one.
                if i > 0, let wide, let data = AVCaptureDevice.extrinsicMatrix(from: wide, to: device),
                    data.count >= MemoryLayout<matrix_float4x3>.size
                {
                    let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float4x3.self) }
                    lens.fromFirst = (0..<3).flatMap { row in (0..<4).map { m[$0][row] } }
                }
                return lens
            }
            let multi = session as? AVCaptureMultiCamSession
            let format = videoOutputs.first?.videoSettings[kCVPixelBufferPixelFormatTypeKey as String] as? OSType ?? 0
            var result = Description(
                lenses: lenses, frameRate: settings.frameRate, hasSound: soundOutput != nil,
                pixelFormat: String(decoding: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: format >> $0) }, as: UTF8.self),
                hardwareCost: multi?.hardwareCost ?? 0, pressureCost: multi?.systemPressureCost ?? 0)
            result.offered = offered
            if depthOutput != nil, let depth = devices[0].activeDepthDataFormat
            {
                let size = CMVideoFormatDescriptionGetDimensions(depth.formatDescription)
                result.depthWidth = size.width
                result.depthHeight = size.height
            }
            return result
        }

        func observe()
        {
            observers.forEach(NotificationCenter.default.removeObserver)
            func on(_ name: Notification.Name, _ body: @escaping @Sendable (Notification) -> Void) -> any NSObjectProtocol
            {
                NotificationCenter.default.addObserver(forName: name, object: session, queue: nil, using: body)
            }
            observers = [
                on(AVCaptureSession.wasInterruptedNotification) { [weak self] _ in self?.trouble?("The cameras were interrupted.", true) },
                on(AVCaptureSession.interruptionEndedNotification) { [weak self] _ in self?.trouble?(nil, false) },
                on(AVCaptureSession.runtimeErrorNotification) { [weak self] note in
                    self?.trouble?(
                        (note.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "The cameras stopped.", true)
                }
            ]
            pressure = devices.first?.observe(\.systemPressureState, options: [.new]) { [weak self] device, _ in
                let level = device.systemPressureState.level
                self?.trouble?(
                    level == .serious || level == .critical ? "This iPhone is getting hot. It may soon stop recording." : nil, false)
            }
        }

        // MARK: What a frame says about itself

        /// Focal length, center and exposure of a frame, in its pixels
        public static func lens(of sample: CMSampleBuffer, number: Int) -> LensSample
        {
            var result = LensSample(time: 0, lens: number)
            if let data = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
                data.count >= MemoryLayout<matrix_float3x3>.size
            {
                let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
                result.focal = [m[0][0], m[1][1]]
                result.center = [m[2][0], m[2][1]]
            }
            if let exif = CMGetAttachment(sample, key: "{Exif}" as CFString, attachmentModeOut: nil) as? [String: Any]
            {
                result.exposure = (exif["ExposureTime"] as? NSNumber)?.doubleValue
                result.iso = (exif["ISOSpeedRatings"] as? [NSNumber])?.first?.doubleValue
            }
            return result
        }
    }

    extension CameraRig: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate,
        AVCaptureDataOutputSynchronizerDelegate
    {
        public func captureOutput(_ captured: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection)
        {
            if captured !== soundOutput
            {
                saw(1, sample)
            }
            if captured === soundOutput
            {
                output?.sound(sample)
            }
            else if let i = videoOutputs.firstIndex(where: { $0 === captured })
            {
                output?.video(sample, i)
            }
        }

        public func captureOutput(_ captured: AVCaptureOutput, didDrop sample: CMSampleBuffer, from connection: AVCaptureConnection)
        {
            watch.missed(
                (CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_DroppedFrameReason, attachmentModeOut: nil) as? String)
                    ?? "unknown")
        }

        func saw(_ source: Int, _ sample: CMSampleBuffer)
        {
            watch.saw(source, at: CMSampleBufferGetPresentationTimeStamp(sample).seconds, now: CMClockGetTime(clock).seconds)
        }
    }
#endif
