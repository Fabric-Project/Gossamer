#if os(iOS)
    import AVFoundation
    import GossamerCore
    import simd

    extension CameraRig
    {
        /// What the HEVC encoder reads directly. Lossless compression saves memory traffic, and with two cameras that is what gets short first.
        static func pixelFormat(_ output: AVCaptureVideoDataOutput) -> OSType
        {
            [kCVPixelFormatType_Lossless_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange].first(
                where: output.availableVideoPixelFormatTypes.contains)
                ?? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        }

        /// The wanted sizes, or the largest below them that the phone can handle from all cameras at once
        func chooseFormats(_ inputs: [AVCaptureDeviceInput], _ settings: RigSettings) throws
        {
            let rate = settings.frameRate
            let all = inputs.enumerated().map { i, input in
                input.device.formats.filter { isUsable($0, rate, needsDepth: i == 0 && depthOutput != nil) }
            }
            offered = all.map(Self.sizes)
            for (input, sizes) in zip(inputs, offered)
            {
                CaptureLog.note("\(input.device.localizedName) can do " + sizes.map { "\($0.width)×\($0.height)" }.joined(separator: ", "))
            }
            // Up to 1 it can go on forever, and above only for a while. Takes are short, so larger pictures are worth some of that, and all of it
            // to who asked for them. How long 2 lasts has yet to be measured.
            let mostPressure: Float = settings.size == nil && settings.secondSize == nil ? 2 : .infinity
            var fallback: [AVCaptureDevice.Format]?
            for sizes in SizePlan.tries(wanted: [settings.size, settings.secondSize], offered: offered)
            {
                let formats = zip(all, sizes).map(Self.cheapest)
                try apply(formats, inputs, rate)
                guard let multi = session as? AVCaptureMultiCamSession else
                {
                    return
                }
                CaptureLog.note(
                    "\(sizes.map { "\($0.width)×\($0.height)" }.joined(separator: " + ")): cost \(multi.hardwareCost), pressure \(multi.systemPressureCost)")
                if multi.hardwareCost <= 1, multi.systemPressureCost <= mostPressure
                {
                    return
                }
                if multi.hardwareCost <= 1, fallback == nil
                {
                    fallback = formats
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

        private static func sizes(_ formats: [AVCaptureDevice.Format]) -> [PictureSize]
        {
            Set(formats.map(size)).sorted { ($0.pixels, $0.width) > ($1.pixels, $1.width) }
        }

        private static func size(_ format: AVCaptureDevice.Format) -> PictureSize
        {
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            return PictureSize(Int(size.width), Int(size.height))
        }

        /// Binned ones cost much less.
        private static func cheapest(_ formats: [AVCaptureDevice.Format], _ wanted: PictureSize) -> AVCaptureDevice.Format
        {
            let fitting = formats.filter { size($0) == wanted }
            return fitting.first(where: \.isVideoBinned) ?? fitting[0]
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
