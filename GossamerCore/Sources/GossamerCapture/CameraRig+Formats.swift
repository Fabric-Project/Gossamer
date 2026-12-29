#if os(iOS)
    import AVFoundation
    import GossamerCore
    import simd

    extension CameraRig
    {
        /// The first ones see the whole sensor (4:3), which is the most.
        private static let sizes = [(1920, 1440), (1920, 1080), (1440, 1080), (1280, 960), (1280, 720), (640, 480)]

        /// What the HEVC encoder reads directly. Lossless compression saves memory traffic, and with two cameras that is what gets short first.
        static func pixelFormat(_ output: AVCaptureVideoDataOutput) -> OSType
        {
            [kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange].first(
                where: output.availableVideoPixelFormatTypes.contains)
                ?? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        }

        /// The largest pictures that the phone can handle from all cameras at once
        func chooseFormats(_ inputs: [AVCaptureDeviceInput], rate: Int) throws
        {
            let all = inputs.enumerated().map { i, input in
                input.device.formats.filter { isUsable($0, rate, needsDepth: i == 0 && depthOutput != nil) }
            }
            for (input, formats) in zip(inputs, all)
            {
                note(input.device, formats)
            }
            guard all.allSatisfy({ !$0.isEmpty }) else
            {
                throw Failure.tooMuch
            }
            var fallback: [AVCaptureDevice.Format]?
            for (width, height) in Self.sizes
            {
                let some = all.map { Self.nearest($0, width, height) }
                try apply(some, inputs, rate)
                guard let multi = session as? AVCaptureMultiCamSession else
                {
                    return
                }
                // Up to 1 it can go on forever, and above only for a while. Takes are short, so larger pictures are worth some of that. How long 2 lasts has yet to be measured.
                if multi.hardwareCost <= 1, multi.systemPressureCost <= 2
                {
                    return
                }
                if multi.hardwareCost <= 1, fallback == nil
                {
                    fallback = some
                }
            }
            guard let fallback else
            {
                throw Failure.tooMuch
            }
            try apply(fallback, inputs, rate)
        }

        private func isUsable(_ format: AVCaptureDevice.Format, _ rate: Int, needsDepth: Bool) -> Bool
        {
            let types = [kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
            let rate = Double(rate)
            return (!(session is AVCaptureMultiCamSession) || format.isMultiCamSupported)
                && types.contains(CMFormatDescriptionGetMediaSubType(format.formatDescription))
                && format.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= rate && $0.maxFrameRate >= rate }
                && (!needsDepth || Self.depthFormat(format) != nil)
        }

        private func note(_ device: AVCaptureDevice, _ formats: [AVCaptureDevice.Format])
        {
            let sizes = Set(formats.map(Self.size)).sorted { $0.x * $0.y > $1.x * $1.y }
            CaptureLog.note("\(device.localizedName) can do " + sizes.map { "\($0.x)×\($0.y)" }.joined(separator: ", "))
        }

        private static func size(_ format: AVCaptureDevice.Format) -> SIMD2<Int>
        {
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            return SIMD2(Int(size.width), Int(size.height))
        }

        private static func nearest(_ formats: [AVCaptureDevice.Format], _ width: Int, _ height: Int) -> AVCaptureDevice.Format
        {
            formats.min { distance($0, width, height) < distance($1, width, height) }!
        }

        /// Binned ones cost much less.
        private static func distance(_ format: AVCaptureDevice.Format, _ width: Int, _ height: Int) -> (Int, Int)
        {
            let size = size(format)
            return (abs(size.x - width) + abs(size.y - height), format.isVideoBinned ? 0 : 1)
        }

        private static func depthFormat(_ format: AVCaptureDevice.Format) -> AVCaptureDevice.Format?
        {
            format.supportedDepthDataFormats.filter {
                CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_DepthFloat16
            }
            .max {
                CMVideoFormatDescriptionGetDimensions($0.formatDescription).width
                    < CMVideoFormatDescriptionGetDimensions($1.formatDescription).width
            }
        }

        private func apply(_ formats: [AVCaptureDevice.Format], _ inputs: [AVCaptureDeviceInput], _ rate: Int) throws
        {
            let duration = CMTime(value: 1, timescale: CMTimeScale(rate))
            for (i, (format, input)) in zip(formats, inputs).enumerated()
            {
                let device = input.device
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }
                device.activeFormat = format
                device.activeVideoMinFrameDuration = duration
                device.activeVideoMaxFrameDuration = duration
                if session is AVCaptureMultiCamSession
                {
                    input.videoMinFrameDurationOverride = duration
                } // Or it pays for the fastest that the format can do
                if format.supportedColorSpaces.contains(.sRGB)
                {
                    device.activeColorSpace = .sRGB
                }
                if i == 0, depthOutput != nil, let depth = Self.depthFormat(format)
                {
                    device.activeDepthDataFormat = depth
                    if let fastest = depth.videoSupportedFrameRateRanges.map(\.minFrameDuration).min()
                    {
                        device.activeDepthDataMinFrameDuration = max(fastest, duration)
                    }
                }
            }
        }
    }
#endif
