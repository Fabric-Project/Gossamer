#if os(iOS) && DEBUG
    import AVFoundation

    /// Runs LiDAR in different ways, one after another, and prints which distances it reports in each. To find out what decides how near it can measure: hold the
    /// phone still, with something 30 cm in front of a part of the view.
    public final class DepthProbe: NSObject, AVCaptureDepthDataOutputDelegate, @unchecked Sendable
    { // All on `queue` while a session runs
        private let queue = DispatchQueue(label: "graphics.fabric.gossamer.probe")
        private var values: [Float] = [], unknown = 0, frames = 0, about = ""

        public static func run(seconds: Double = 2)
        {
            guard let lidar = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back) else
            {
                print("[probe] no LiDAR")
                return
            }
            func isFloat(_ f: AVCaptureDevice.Format) -> Bool
            {
                [kCVPixelFormatType_DepthFloat16, kCVPixelFormatType_DepthFloat32].contains(
                    CMFormatDescriptionGetMediaSubType(f.formatDescription))
            }
            for (i, f) in lidar.formats.enumerated() where !f.supportedDepthDataFormats.isEmpty
            {
                print(
                    "[probe] format \(i): \(name(f)), \(f.isVideoBinned ? "binned" : "not binned"), \(f.isMultiCamSupported ? "several cameras" : "alone only"), depth "
                        + f.supportedDepthDataFormats.map(name).joined(separator: " "))
            }
            // One of each kind is enough: video size, binning, and size of depth
            var tried = Set<String>()
            for f in lidar.formats
            where CMFormatDescriptionGetMediaSubType(f.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            {
                for d in f.supportedDepthDataFormats
                where isFloat(d) && CMFormatDescriptionGetMediaSubType(d.formatDescription) == kCVPixelFormatType_DepthFloat16
                {
                    for filters in [false, true]
                    {
                        let key = "\(name(f)) \(f.isVideoBinned) \(name(d)) \(filters)"
                        guard tried.insert(key).inserted, CMVideoFormatDescriptionGetDimensions(f.formatDescription).width >= 1280 else
                        {
                            continue
                        }
                        DepthProbe().measure(lidar, f, d, filters: filters, others: [], seconds)
                        if f.isMultiCamSupported, !filters, AVCaptureMultiCamSession.isMultiCamSupported
                        {
                            DepthProbe().measure(lidar, f, d, filters: filters, others: [], isMulti: true, seconds)
                            for other in [AVCaptureDevice.DeviceType.builtInUltraWideCamera, .builtInTelephotoCamera]
                            {
                                DepthProbe().measure(lidar, f, d, filters: filters, others: [other], isMulti: true, seconds)
                            }
                        }
                    }
                }
            }
            print("[probe] done")
        }

        private static func name(_ f: AVCaptureDevice.Format) -> String
        {
            let size = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            let type = CMFormatDescriptionGetMediaSubType(f.formatDescription)
            return "\(size.width)×\(size.height) "
                + String(decoding: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: type >> $0) }, as: UTF8.self)
        }

        private func measure(
            _ lidar: AVCaptureDevice, _ format: AVCaptureDevice.Format, _ depth: AVCaptureDevice.Format, filters: Bool,
            others: [AVCaptureDevice.DeviceType], isMulti: Bool = false, _ seconds: Double
        )
        {
            let session = isMulti ? AVCaptureMultiCamSession() : AVCaptureSession()
            let output = AVCaptureDepthDataOutput()
            let video = AVCaptureVideoDataOutput()
            let title =
                "\(Self.name(format)) \(format.isVideoBinned ? "binned" : "not binned"), depth \(Self.name(depth)), \(filters ? "filtered" : "unfiltered"), \(isMulti ? "multi" : "plain") session"
                + others.map { " + \($0.rawValue.replacingOccurrences(of: "AVCaptureDeviceTypeBuiltIn", with: ""))" }.joined()
            do
            {
                session.beginConfiguration()
                let input = try AVCaptureDeviceInput(device: lidar)
                guard session.canAddInput(input) else
                {
                    print("[probe] \(title): refused")
                    return
                }
                session.addInput(input)
                session.addOutput(video)
                guard session.canAddOutput(output) else
                {
                    print("[probe] \(title): no depth")
                    return
                }
                session.addOutput(output)
                for type in others
                {
                    guard let device = AVCaptureDevice.default(type, for: .video, position: .back),
                        let small = device.formats.first(where: {
                            $0.isMultiCamSupported && CMVideoFormatDescriptionGetDimensions($0.formatDescription).width == 1920
                        })
                    else
                    {
                        continue
                    }
                    let own = try AVCaptureDeviceInput(device: device)
                    let second = AVCaptureVideoDataOutput()
                    guard session.canAddInput(own), session.canAddOutput(second) else
                    {
                        print("[probe] \(title): refused")
                        return
                    }
                    session.addInput(own)
                    session.addOutput(second)
                    try device.lockForConfiguration()
                    device.activeFormat = small
                    device.unlockForConfiguration()
                }
                output.isFilteringEnabled = filters
                output.setDelegate(self, callbackQueue: queue)
                try lidar.lockForConfiguration()
                lidar.activeFormat = format
                lidar.activeDepthDataFormat = depth
                lidar.unlockForConfiguration()
                session.commitConfiguration()
            }
            catch
            {
                print("[probe] \(title): \(error)")
                return
            }
            session.startRunning()
            Thread.sleep(forTimeInterval: seconds + 0.7)
            session.stopRunning()
            queue.sync {
                values.sort()
                func at(_ share: Double) -> String
                {
                    values.isEmpty ? "-" : String(format: "%.3f", values[Int(Double(values.count - 1) * share)])
                }
                print(
                    "[probe] \(title): \(frames) frames, nearest \(at(0)), 1% \(at(0.01)), 10% \(at(0.1)), half \(at(0.5)), 90% \(at(0.9)) m, unknown \(100 * unknown / max(unknown + values.count, 1))%\(about)"
                )
            }
        }

        public func depthDataOutput(
            _ output: AVCaptureDepthDataOutput, didOutput data: AVDepthData, timestamp: CMTime, connection: AVCaptureConnection
        )
        {
            frames += 1
            guard frames > 8, frames % 5 == 0 else
            {
                return
            } // The first ones may still settle
            about =
                ", \(data.depthDataAccuracy == .absolute ? "absolute" : "relative"), \(data.depthDataQuality == .high ? "high" : "low") quality"
            let map = data.depthDataMap
            CVPixelBufferLockBaseAddress(map, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
            for y in 0..<CVPixelBufferGetHeight(map)
            {
                let row = (CVPixelBufferGetBaseAddress(map)! + y * CVPixelBufferGetBytesPerRow(map)).assumingMemoryBound(to: Float16.self)
                for x in 0..<CVPixelBufferGetWidth(map)
                {
                    if row[x].isFinite, row[x] > 0
                    {
                        values.append(Float(row[x]))
                    }
                    else
                    {
                        unknown += 1
                    }
                }
            }
        }
    }
#endif
