#if os(iOS)
import AVFoundation
import GossamerCore
import simd

/// The phone's rear cameras, LiDAR and microphone in one session.
///
/// Everything arrives on `queue`, in the surfaces that the camera filled. Whoever gets them must hand them on at once, for the camera has only a few.
public final class CameraRig: NSObject, @unchecked Sendable { // The session is set up on `setup`, everything else happens on `queue`.
    public struct Output {
        public var video: (CMSampleBuffer, _ lens: Int) -> Void
        public var depth: (CVPixelBuffer, CMTime) -> Void
        public var sound: (CMSampleBuffer) -> Void
        public init(video: @escaping (CMSampleBuffer, Int) -> Void, depth: @escaping (CVPixelBuffer, CMTime) -> Void, sound: @escaping (CMSampleBuffer) -> Void) {
            (self.video, self.depth, self.sound) = (video, depth, sound)
        }
    }

    /// What runs, which may be less than what was asked for
    public struct Description: Sendable, Equatable {
        public var lenses: [CaptureInfo.Lens]
        public var depthWidth: Int32 = 0, depthHeight: Int32 = 0
        public var frameRate: Int
        public var hasSound: Bool
        public var pixelFormat: String
        /// Shares of what the phone can do. Above 1, it can't keep it up for long.
        public var hardwareCost, pressureCost: Float
        public var depth: CMVideoDimensions? { depthWidth > 0 ? CMVideoDimensions(width: depthWidth, height: depthHeight) : nil }
    }

    public enum Failure: LocalizedError {
        case noCamera, notAllowed, tooMuch
        public var errorDescription: String? {
            switch self {
            case .noCamera: "This device has no camera that Gossamer Capture can use."
            case .notAllowed: "Gossamer Capture may not use the camera. Allow it in Settings."
            case .tooMuch: "This iPhone can't run these cameras at the same time."
            }
        }
    }

    public let queue = DispatchQueue(label: "graphics.fabric.gossamer.capture", qos: .userInteractive)
    public let session: AVCaptureSession
    /// Only used on `queue`
    public var output: Output?
    /// Something a person should know, or nil when it is over. `isOver` if the cameras stopped.
    public var trouble: (@Sendable (_ text: String?, _ isOver: Bool) -> Void)?
    /// One for each camera. They show what comes from the camera without going through the app.
    public let previews: [AVCaptureVideoPreviewLayer]

    private let setup = DispatchQueue(label: "graphics.fabric.gossamer.capture.setup", qos: .userInitiated)
    private var videoOutputs: [AVCaptureVideoDataOutput] = []
    private var depthOutput: AVCaptureDepthDataOutput?, soundOutput: AVCaptureAudioDataOutput?
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var devices: [AVCaptureDevice] = []
    /// Only used on `queue`
    private var watch = FrameWatch()
    /// How the wide lens bends the picture, and whether depth is absolute, as LiDAR's first depth told. Only used on `queue`
    private(set) var bend: (center: SIMD2<Float>, shares: [Float])?, depthIsAbsolute: Bool?
    private var coordinator: AVCaptureDevice.RotationCoordinator?
    private var observers: [any NSObjectProtocol] = [], pressure: NSKeyValueObservation?

    private static let types: [(CameraPlan.Kind, AVCaptureDevice.DeviceType)] = [
        (.lidar, .builtInLiDARDepthCamera), (.wide, .builtInWideAngleCamera), (.telephoto, .builtInTelephotoCamera), (.ultraWide, .builtInUltraWideCamera)]

    public override init() {
        session = AVCaptureMultiCamSession.isMultiCamSupported ? AVCaptureMultiCamSession() : AVCaptureSession()
        previews = (0..<2).map { [session] _ in AVCaptureVideoPreviewLayer(sessionWithNoConnection: session) }
        super.init()
        for preview in previews { preview.videoGravity = .resizeAspectFill }
    }

    /// The clock by which everything that arrives is timed
    public var clock: CMClock { session.synchronizationClock ?? CMClockGetHostTimeClock() }

    /// Asks the person once, then remembers.
    public static func askForAccess() async -> (camera: Bool, microphone: Bool) {
        (await AVCaptureDevice.requestAccess(for: .video), await AVCaptureDevice.requestAccess(for: .audio))
    }

    /// How often a frame must be turned a quarter clockwise to be upright, as the phone is held now
    public var quarterTurns: Int { setup.sync { Int(((coordinator?.videoRotationAngleForHorizonLevelCapture ?? 90) / 90).rounded()) % 4 } }

    // MARK: Setting up

    /// Picks cameras and formats and starts them. Takes about a second.
    public func start(_ settings: RigSettings) async throws -> Description {
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { throw Failure.notAllowed }
        return try await withCheckedThrowingContinuation { next in
            setup.async { [self] in
                do {
                    let begun = Date(), found = try configure(settings), ready = Date()
                    if !session.isRunning { session.startRunning() }
                    CaptureLog.note(String(format: "cameras set up in %.2f s, started in %.2f s: ", ready.timeIntervalSince(begun), Date().timeIntervalSince(ready)) + "\(found)")
                    for device in devices { CaptureLog.note("\(device.localizedName): \(device.activeFormat), depth \(device.activeDepthDataFormat.map { "\($0)" } ?? "none"), pressure \(device.systemPressureState.level.rawValue)") }
                    next.resume(returning: found)
                } catch { next.resume(throwing: error) }
            }
        }
    }

    public func stop() { setup.async { [self] in session.stopRunning() } }

    private func configure(_ settings: RigSettings) throws -> Description {
        let search = AVCaptureDevice.DiscoverySession(deviceTypes: Self.types.map(\.1), mediaType: .video, position: .back)
        func kind(_ device: AVCaptureDevice) -> CameraPlan.Kind? { Self.types.first { $0.1 == device.deviceType }?.0 }
        let isMulti = session is AVCaptureMultiCamSession
        guard let plan = CameraPlan.choose(second: settings.second, available: Set(search.devices.compactMap(kind)),
                                           together: isMulti ? search.supportedMultiCamDeviceSets.map { Set($0.compactMap(kind)) } : []) else { throw Failure.noCamera }
        let chosen = [plan.first, plan.second].compactMap { $0 }.compactMap { k in search.devices.first { kind($0) == k } }

        session.beginConfiguration()
        do {
            defer { session.commitConfiguration() }
            session.connections.forEach(session.removeConnection)
            session.inputs.forEach(session.removeInput)
            session.outputs.forEach(session.removeOutput)
            (videoOutputs, depthOutput, soundOutput, synchronizer, devices) = ([], nil, nil, nil, chosen)
            if !isMulti { session.sessionPreset = .inputPriority }
            session.automaticallyConfiguresCaptureDeviceForWideColor = false
            session.automaticallyConfiguresApplicationAudioSession = false

            let inputs = try chosen.map { try AVCaptureDeviceInput(device: $0) }
            for (i, input) in inputs.enumerated() {
                guard session.canAddInput(input) else { throw Failure.tooMuch }
                session.addInputWithNoConnections(input)
                guard let port = input.ports(for: .video, sourceDeviceType: input.device.deviceType, sourceDevicePosition: .back).first else { throw Failure.noCamera }
                let output = AVCaptureVideoDataOutput()
                // Late frames wait for the encoder instead of being thrown away. All this app does with one is to hand it on.
                output.alwaysDiscardsLateVideoFrames = false
                guard session.canAddOutput(output) else { throw Failure.tooMuch }
                session.addOutputWithNoConnections(output)
                let connection = AVCaptureConnection(inputPorts: [port], output: output)
                guard session.canAddConnection(connection) else { throw Failure.tooMuch }
                session.addConnection(connection)
                // Both would change what a pixel stands for.
                if connection.isVideoStabilizationSupported { connection.preferredVideoStabilizationMode = .off }
                if connection.isCameraIntrinsicMatrixDeliverySupported { connection.isCameraIntrinsicMatrixDeliveryEnabled = true }
                videoOutputs.append(output)
                let preview = AVCaptureConnection(inputPort: port, videoPreviewLayer: previews[i])
                if session.canAddConnection(preview) {
                    session.addConnection(preview)
                    if preview.isVideoRotationAngleSupported(90) { preview.videoRotationAngle = 90 } // The app itself stays upright.
                }
            }
            if plan.first == .lidar, let port = inputs[0].ports(for: .depthData, sourceDeviceType: inputs[0].device.deviceType, sourceDevicePosition: .back).first {
                let output = AVCaptureDepthDataOutput()
                output.isFilteringEnabled = false // Holes filled in with guesses are worse than holes.
                output.alwaysDiscardsLateDepthData = false
                if session.canAddOutput(output) {
                    session.addOutputWithNoConnections(output)
                    let connection = AVCaptureConnection(inputPorts: [port], output: output)
                    if session.canAddConnection(connection) { session.addConnection(connection); depthOutput = output; queue.async { [self] in (bend, depthIsAbsolute) = (nil, nil) } } else { session.removeOutput(output) }
                }
            }
            addMicrophone()
            try chooseFormats(inputs, rate: settings.frameRate)
            for (output, device) in zip(videoOutputs, chosen) {
                output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Self.pixelFormat(output)]
                try prepare(device, settings)
            }
        }
        if let depthOutput {
            let both = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutputs[0], depthOutput])
            both.setDelegate(self, queue: queue)
            synchronizer = both
        } else { videoOutputs.first?.setSampleBufferDelegate(self, queue: queue) }
        coordinator = chosen.first.map { AVCaptureDevice.RotationCoordinator(device: $0, previewLayer: nil) }
        videoOutputs.dropFirst().forEach { $0.setSampleBufferDelegate(self, queue: queue) }
        soundOutput?.setSampleBufferDelegate(self, queue: queue)
        observe()
        return describe(plan, settings)
    }

    private func addMicrophone() {
        guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized, let microphone = AVCaptureDevice.default(for: .audio), let input = try? AVCaptureDeviceInput(device: microphone) else { return }
        // Without the phone's own processing, which delays sound and changes it
        try? AVAudioSession.sharedInstance().setCategory(.playAndRecord, mode: .measurement, options: [.mixWithOthers])
        try? AVAudioSession.sharedInstance().setActive(true)
        let output = AVCaptureAudioDataOutput()
        guard session.canAddInput(input), session.canAddOutput(output) else { return }
        session.addInputWithNoConnections(input)
        session.addOutputWithNoConnections(output)
        guard let port = input.ports.first(where: { $0.mediaType == .audio && $0.sourceDevicePosition == .unspecified }) ?? input.ports.first(where: { $0.mediaType == .audio }) else { return }
        let connection = AVCaptureConnection(inputPorts: [port], output: output)
        if session.canAddConnection(connection) { session.addConnection(connection); soundOutput = output }
    }

    /// What the HEVC encoder reads directly. Lossless compression saves memory traffic, and with two cameras that is what gets short first.
    private static func pixelFormat(_ output: AVCaptureVideoDataOutput) -> OSType {
        [kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange].first(where: output.availableVideoPixelFormatTypes.contains)
            ?? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    }

    /// The largest pictures that the phone can handle from all cameras at once. The whole sensor (4:3) comes first, for it sees the most.
    private func chooseFormats(_ inputs: [AVCaptureDeviceInput], rate: Int) throws {
        let isMulti = session is AVCaptureMultiCamSession, wantsDepth = depthOutput != nil
        func formats(_ i: Int) -> [AVCaptureDevice.Format] {
            inputs[i].device.formats.filter { f in
                let type = CMFormatDescriptionGetMediaSubType(f.formatDescription)
                return (!isMulti || f.isMultiCamSupported) && (type == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || type == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
                    && f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= Double(rate) && $0.maxFrameRate >= Double(rate) }
                    && (i > 0 || !wantsDepth || Self.depthFormat(f) != nil)
            }
        }
        let all = inputs.indices.map(formats)
        for (input, formats) in zip(inputs, all) {
            let sizes = Set(formats.map { f in let size = CMVideoFormatDescriptionGetDimensions(f.formatDescription); return SIMD2(Int(size.width), Int(size.height)) })
            CaptureLog.note("\(input.device.localizedName) can do " + sizes.sorted { $0.x * $0.y > $1.x * $1.y }.map { "\($0.x)×\($0.y)" }.joined(separator: ", "))
        }
        guard all.allSatisfy({ !$0.isEmpty }) else { throw Failure.tooMuch }
        var fallback: [AVCaptureDevice.Format]?
        for (w, h) in [(1920, 1440), (1920, 1080), (1440, 1080), (1280, 960), (1280, 720), (640, 480)] {
            let some = all.map { formats in
                formats.min { a, b in
                    func distance(_ f: AVCaptureDevice.Format) -> (Int, Int) {
                        let size = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
                        return (abs(Int(size.width) - w) + abs(Int(size.height) - h), f.isVideoBinned ? 0 : 1) // Binned ones cost much less.
                    }
                    return distance(a) < distance(b)
                }!
            }
            try apply(some, inputs, rate)
            guard let multi = session as? AVCaptureMultiCamSession else { return }
            // Up to 1 it can go on forever, and above only for a while. Takes are short, so larger pictures are worth some of that. How long 2 lasts has yet to be measured.
            if multi.hardwareCost <= 1, multi.systemPressureCost <= 2 { return }
            if multi.hardwareCost <= 1, fallback == nil { fallback = some }
        }
        guard let fallback else { throw Failure.tooMuch }
        try apply(fallback, inputs, rate)
    }

    private static func depthFormat(_ format: AVCaptureDevice.Format) -> AVCaptureDevice.Format? {
        format.supportedDepthDataFormats.filter { CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_DepthFloat16 }
            .max { CMVideoFormatDescriptionGetDimensions($0.formatDescription).width < CMVideoFormatDescriptionGetDimensions($1.formatDescription).width }
    }

    private func apply(_ formats: [AVCaptureDevice.Format], _ inputs: [AVCaptureDeviceInput], _ rate: Int) throws {
        let duration = CMTime(value: 1, timescale: CMTimeScale(rate))
        for (i, (format, input)) in zip(formats, inputs).enumerated() {
            let device = input.device
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.activeFormat = format
            (device.activeVideoMinFrameDuration, device.activeVideoMaxFrameDuration) = (duration, duration)
            if session is AVCaptureMultiCamSession { input.videoMinFrameDurationOverride = duration } // Or it pays for the fastest that the format can do
            if format.supportedColorSpaces.contains(.sRGB) { device.activeColorSpace = .sRGB }
            if i == 0, depthOutput != nil, let depth = Self.depthFormat(format) {
                device.activeDepthDataFormat = depth
                if let fastest = depth.videoSupportedFrameRateRanges.map(\.minFrameDuration).min() { device.activeDepthDataMinFrameDuration = max(fastest, duration) }
            }
        }
    }

    private func prepare(_ device: AVCaptureDevice, _ settings: RigSettings) throws {
        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        let longest = CMTime(value: 1, timescale: CMTimeScale(max(settings.shutter, settings.frameRate, 1))) // Longer than a frame would cost frames
        device.activeMaxExposureDuration = min(max(longest, device.activeFormat.minExposureDuration), device.activeFormat.maxExposureDuration)
        Self.follow(device)
    }

    private static func follow(_ device: AVCaptureDevice) {
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
    }

    /// Keeps focus, exposure and white balance as they are, or lets them follow the scene again.
    public func lock(_ isLocked: Bool) {
        setup.async { [self] in
            for device in devices {
                guard (try? device.lockForConfiguration()) != nil else { continue }
                defer { device.unlockForConfiguration() }
                guard isLocked else { Self.follow(device); continue }
                if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
                if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
                if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
            }
        }
    }

    private func describe(_ plan: CameraPlan, _ settings: RigSettings) -> Description {
        let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        let lenses = zip([plan.first, plan.second].compactMap { $0 }, devices).enumerated().map { i, found in
            let (kind, device) = found, size = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
            var lens = CaptureInfo.Lens(name: CameraPlan.name(kind), width: Int(size.width), height: Int(size.height))
            // Until frames tell better
            lens.focal = SIMD2(repeating: Float(size.width) / 2 / tan(device.activeFormat.videoFieldOfView * .pi / 360))
            lens.center = SIMD2(Float(size.width), Float(size.height)) / 2
            // Only single cameras have a place, and LiDAR's is a pair whose pictures come from the wide one.
            if i > 0, let wide, let data = AVCaptureDevice.extrinsicMatrix(from: wide, to: device), data.count >= MemoryLayout<matrix_float4x3>.size {
                let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float4x3.self) }
                lens.fromFirst = (0..<3).flatMap { row in (0..<4).map { m[$0][row] } }
            }
            return lens
        }
        let multi = session as? AVCaptureMultiCamSession, format = videoOutputs.first?.videoSettings[kCVPixelBufferPixelFormatTypeKey as String] as? OSType ?? 0
        var result = Description(lenses: lenses, frameRate: settings.frameRate, hasSound: soundOutput != nil,
                                 pixelFormat: String(decoding: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: format >> $0) }, as: UTF8.self),
                                 hardwareCost: multi?.hardwareCost ?? 0, pressureCost: multi?.systemPressureCost ?? 0)
        if depthOutput != nil, let depth = devices[0].activeDepthDataFormat {
            let size = CMVideoFormatDescriptionGetDimensions(depth.formatDescription)
            (result.depthWidth, result.depthHeight) = (size.width, size.height)
        }
        return result
    }

    private func observe() {
        observers.forEach(NotificationCenter.default.removeObserver)
        func on(_ name: Notification.Name, _ body: @escaping @Sendable (Notification) -> Void) -> any NSObjectProtocol {
            NotificationCenter.default.addObserver(forName: name, object: session, queue: nil, using: body)
        }
        observers = [
            on(AVCaptureSession.wasInterruptedNotification) { [weak self] _ in self?.trouble?("The cameras were interrupted.", true) },
            on(AVCaptureSession.interruptionEndedNotification) { [weak self] _ in self?.trouble?(nil, false) },
            on(AVCaptureSession.runtimeErrorNotification) { [weak self] note in
                self?.trouble?((note.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "The cameras stopped.", true)
            }]
        pressure = devices.first?.observe(\.systemPressureState, options: [.new]) { [weak self] device, _ in
            let level = device.systemPressureState.level
            self?.trouble?(level == .serious || level == .critical ? "This iPhone is getting hot. It may soon stop recording." : nil, false)
        }
    }

    // MARK: What a frame says about itself

    /// Focal length, center and exposure of a frame, in its pixels
    public static func lens(of sample: CMSampleBuffer, number: Int) -> LensSample {
        var result = LensSample(time: 0, lens: number)
        if let data = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data, data.count >= MemoryLayout<matrix_float3x3>.size {
            let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
            (result.focal, result.center) = ([m[0][0], m[1][1]], [m[2][0], m[2][1]])
        }
        if let exif = CMGetAttachment(sample, key: "{Exif}" as CFString, attachmentModeOut: nil) as? [String: Any] {
            result.exposure = (exif["ExposureTime"] as? NSNumber)?.doubleValue
            result.iso = (exif["ISOSpeedRatings"] as? [NSNumber])?.first?.doubleValue
        }
        return result
    }
}

extension CameraRig: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate, AVCaptureDataOutputSynchronizerDelegate {
    public func captureOutput(_ captured: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        if captured !== soundOutput { saw(1, sample) }
        if captured === soundOutput { output?.sound(sample) } else if let i = videoOutputs.firstIndex(where: { $0 === captured }) { output?.video(sample, i) }
    }

    public func captureOutput(_ captured: AVCaptureOutput, didDrop sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        watch.missed((CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_DroppedFrameReason, attachmentModeOut: nil) as? String) ?? "unknown")
    }

    private func saw(_ source: Int, _ sample: CMSampleBuffer) { watch.saw(source, at: CMSampleBufferGetPresentationTimeStamp(sample).seconds, now: CMClockGetTime(clock).seconds) }

    /// The wide frame together with LiDAR's of the same moment
    public func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer, didOutput data: AVCaptureSynchronizedDataCollection) {
        if let first = videoOutputs.first, let video = data.synchronizedData(for: first) as? AVCaptureSynchronizedSampleBufferData {
            if video.sampleBufferWasDropped { watch.missed("wide \(video.droppedReason.rawValue)") } else { saw(0, video.sampleBuffer) }
        }
        defer { // Depth first, so that it is known when its frame comes
            if let first = videoOutputs.first, let video = data.synchronizedData(for: first) as? AVCaptureSynchronizedSampleBufferData, !video.sampleBufferWasDropped { output?.video(video.sampleBuffer, 0) }
        }
        if let depthOutput, let depth = data.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData {
            if depth.depthDataWasDropped { watch.missed("depth \(depth.droppedReason.rawValue)") } else { watch.saw(2, at: depth.timestamp.seconds, now: CMClockGetTime(clock).seconds) }
        } else if depthOutput != nil { watch.missed("no depth") }
        if let depthOutput, let depth = data.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData, !depth.depthDataWasDropped {
            let found = depth.depthData
            if depthIsAbsolute == nil {
                depthIsAbsolute = found.depthDataAccuracy == .absolute
                CaptureLog.note("depth \(found.depthDataAccuracy == .absolute ? "absolute" : "relative"), \(found.depthDataQuality == .high ? "high" : "low") quality, \(found.isDepthDataFiltered ? "" : "un")filtered, lens \(found.cameraCalibrationData == nil ? "unknown" : "known")")
            }
            if bend == nil, let lens = found.cameraCalibrationData, let table = lens.lensDistortionLookupTable, let size = devices.first.map({ CMVideoFormatDescriptionGetDimensions($0.activeFormat.formatDescription) }) {
                // The table leads from corrected places to those in the video, says AVCameraCalibrationData.h, unlike the inverse one.
                bend = (SIMD2(Float(lens.lensDistortionCenter.x), Float(lens.lensDistortionCenter.y)) * Float(size.width) / Float(lens.intrinsicMatrixReferenceDimensions.width),
                        table.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
            }
            // LiDAR only gives other formats if this one was refused, and converting makes a copy.
            output?.depth(found.depthDataType == kCVPixelFormatType_DepthFloat16 ? found.depthDataMap : found.converting(toDepthDataType: kCVPixelFormatType_DepthFloat16).depthDataMap, depth.timestamp)
        }
    }
}
#endif
