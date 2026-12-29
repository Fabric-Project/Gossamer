#if os(iOS) && DEBUG
    import AVFoundation

    /// Prints which picture sizes the rear cameras can do, alone and in pairs, and what each pair costs. Nothing is recorded.
    public enum FormatProbe
    {
        private static let depthType = kCVPixelFormatType_DepthFloat16

        public static func run(rates: [Int] = [30, 60])
        {
            let wide = CameraRig.types.lazy.compactMap { AVCaptureDevice.default($0.1, for: .video, position: .back) }.first
            let devices = CameraRig.types.compactMap { AVCaptureDevice.default($0.1, for: .video, position: .back) }
            devices.forEach(list)
            guard let wide, AVCaptureMultiCamSession.isMultiCamSupported else
            {
                print("[formats] done")
                return
            }
            for second in devices where [.builtInUltraWideCamera, .builtInTelephotoCamera].contains(second.deviceType)
            {
                for rate in rates
                {
                    measurePairs(wide, second, rate)
                }
            }
            print("[formats] done")
        }

        private static func list(_ device: AVCaptureDevice)
        {
            for format in device.formats
            {
                let fastest = format.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
                let depth = format.supportedDepthDataFormats.map(name).joined(separator: " ")
                print(
                    "[formats] \(device.localizedName): \(name(format)), up to \(Int(fastest)) fps, \(format.isVideoBinned ? "binned" : "full"), "
                        + "\(format.isMultiCamSupported ? "several" : "alone"), \(format.videoFieldOfView)°, depth \(depth.isEmpty ? "none" : depth)")
            }
        }

        private static func measurePairs(_ first: AVCaptureDevice, _ second: AVCaptureDevice, _ rate: Int)
        {
            let needsDepth = first.deviceType == .builtInLiDARDepthCamera
            for a in candidates(first, rate, needsDepth: needsDepth)
            {
                for b in candidates(second, rate, needsDepth: false)
                {
                    let result = (try? cost([(first, a), (second, b)], rate, hasDepth: needsDepth)) ?? "refused"
                    print("[formats] \(rate) fps, \(second.localizedName): \(title(a)) + \(title(b)): \(result)")
                }
            }
        }

        private static func candidates(_ device: AVCaptureDevice, _ rate: Int, needsDepth: Bool) -> [AVCaptureDevice.Format]
        {
            device.formats.filter { format in
                format.isMultiCamSupported && CMVideoFormatDescriptionGetDimensions(format.formatDescription).width >= 1920
                    && CMFormatDescriptionGetMediaSubType(format.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                    && format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= Double(rate) }
                    && (!needsDepth || depth(format) != nil)
            }
        }

        private static func depth(_ format: AVCaptureDevice.Format) -> AVCaptureDevice.Format?
        {
            format.supportedDepthDataFormats.last { CMFormatDescriptionGetMediaSubType($0.formatDescription) == depthType }
        }

        private static func cost(_ cameras: [(AVCaptureDevice, AVCaptureDevice.Format)], _ rate: Int, hasDepth: Bool) throws -> String
        {
            let session = AVCaptureMultiCamSession()
            session.beginConfiguration()
            for (device, format) in cameras
            {
                let input = try AVCaptureDeviceInput(device: device)
                session.addInput(input)
                session.addOutput(AVCaptureVideoDataOutput())
                try device.lockForConfiguration()
                device.activeFormat = format
                let duration = CMTime(value: 1, timescale: CMTimeScale(rate))
                device.activeVideoMinFrameDuration = duration
                device.activeVideoMaxFrameDuration = duration
                device.unlockForConfiguration()
                input.videoMinFrameDurationOverride = duration
            }
            if hasDepth
            {
                session.addOutput(AVCaptureDepthDataOutput())
            }
            session.commitConfiguration()
            return String(format: "hardware %.2f, pressure %.2f", session.hardwareCost, session.systemPressureCost)
        }

        private static func title(_ format: AVCaptureDevice.Format) -> String
        {
            "\(name(format)) \(format.isVideoBinned ? "binned" : "full")"
        }

        private static func name(_ format: AVCaptureDevice.Format) -> String
        {
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let type = CMFormatDescriptionGetMediaSubType(format.formatDescription)
            return "\(size.width)×\(size.height) "
                + String(decoding: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: type >> $0) }, as: UTF8.self)
        }
    }
#endif
