#if os(iOS)
    import AVFoundation
    import GossamerCore
    import simd

    extension CameraRig
    {
        /// The wide frame together with LiDAR's of the same moment
        public func dataOutputSynchronizer(
            _ synchronizer: AVCaptureDataOutputSynchronizer, didOutput data: AVCaptureSynchronizedDataCollection
        )
        {
            let video = videoOutputs.first.flatMap { data.synchronizedData(for: $0) as? AVCaptureSynchronizedSampleBufferData }
            let depth = depthOutput.flatMap { data.synchronizedData(for: $0) as? AVCaptureSynchronizedDepthData }
            check(video)
            check(depth)
            // Depth first, so that it is known when its frame comes
            if let depth, !depth.depthDataWasDropped
            {
                handOn(depth)
            }
            if let video, !video.sampleBufferWasDropped
            {
                output?.video(video.sampleBuffer, 0)
            }
        }

        private func check(_ video: AVCaptureSynchronizedSampleBufferData?)
        {
            guard let video else
            {
                return
            }
            if video.sampleBufferWasDropped
            {
                watch.missed("wide \(video.droppedReason.rawValue)")
            }
            else
            {
                saw(0, video.sampleBuffer)
            }
        }

        private func check(_ depth: AVCaptureSynchronizedDepthData?)
        {
            guard let depth else
            {
                if depthOutput != nil
                {
                    watch.missed("no depth")
                }
                return
            }
            if depth.depthDataWasDropped
            {
                watch.missed("depth \(depth.droppedReason.rawValue)")
            }
            else
            {
                watch.saw(2, at: depth.timestamp.seconds, now: CMClockGetTime(clock).seconds)
            }
        }

        private func handOn(_ depth: AVCaptureSynchronizedDepthData)
        {
            let found = depth.depthData
            if depthIsAbsolute == nil
            {
                depthIsAbsolute = found.depthDataAccuracy == .absolute
                note(found)
            }
            if bend == nil
            {
                bend = readBend(found)
            }
            // LiDAR only gives other formats if this one was refused, and converting makes a copy.
            let isHalf = found.depthDataType == kCVPixelFormatType_DepthFloat16
            let map = isHalf ? found.depthDataMap : found.converting(toDepthDataType: kCVPixelFormatType_DepthFloat16).depthDataMap
            output?.depth(map, depth.timestamp)
        }

        private func note(_ depth: AVDepthData)
        {
            let accuracy = depth.depthDataAccuracy == .absolute ? "absolute" : "relative"
            let quality = depth.depthDataQuality == .high ? "high" : "low"
            let filtered = depth.isDepthDataFiltered ? "filtered" : "unfiltered"
            let lens = depth.cameraCalibrationData == nil ? "unknown" : "known"
            CaptureLog.note("depth \(accuracy), \(quality) quality, \(filtered), lens \(lens)")
        }

        /// The table leads from corrected places to those in the video, says AVCameraCalibrationData.h, unlike the inverse one.
        private func readBend(_ depth: AVDepthData) -> (center: SIMD2<Float>, shares: [Float])?
        {
            guard let lens = depth.cameraCalibrationData, let table = lens.lensDistortionLookupTable, let device = devices.first else
            {
                return nil
            }
            let width = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription).width
            let center = SIMD2(Float(lens.lensDistortionCenter.x), Float(lens.lensDistortionCenter.y))
            return (
                center * Float(width) / Float(lens.intrinsicMatrixReferenceDimensions.width),
                table.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            )
        }
    }
#endif
