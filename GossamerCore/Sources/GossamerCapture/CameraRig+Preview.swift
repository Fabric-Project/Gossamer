#if os(iOS)
    import AVFoundation

    extension CameraRig
    {
        /// Gives each camera its preview. Layers belong to the main thread: what others change in them may show only once something else is drawn.
        @MainActor func connectPreviews()
        {
            let session = session
            showPreviewsInUse()
            session.beginConfiguration()
            defer { session.commitConfiguration() }
            for (device, preview) in zip(devices, previews)
            {
                connect(device, preview)
            }
        }

        @MainActor private func connect(_ device: AVCaptureDevice, _ preview: AVCaptureVideoPreviewLayer)
        {
            let input = session.inputs.lazy.compactMap { $0 as? AVCaptureDeviceInput }.first { $0.device == device }
            guard let port = input?.ports(for: .video, sourceDeviceType: device.deviceType, sourceDevicePosition: .back).first else
            {
                return
            }
            let connection = AVCaptureConnection(inputPort: port, videoPreviewLayer: preview)
            guard session.canAddConnection(connection) else
            {
                CaptureLog.note("no preview: its connection was refused")
                return
            }
            session.addConnection(connection)
            turnUpright(connection)
        }

        /// The app itself stays upright.
        private func turnUpright(_ connection: AVCaptureConnection)
        {
            if #available(iOS 17, *)
            {
                if connection.isVideoRotationAngleSupported(90)
                {
                    connection.videoRotationAngle = 90
                }
            }
            else if connection.isVideoOrientationSupported
            {
                connection.videoOrientation = .portrait
            }
        }

        /// Connects the first camera's preview the ordinary way if it stays black. Recording works without a preview, so nothing else would tell.
        @MainActor func checkPreview() async
        {
            let preview = previews[0]
            if await isShowing(preview)
            {
                CaptureLog.note("preview shows: \(Self.describe(preview))")
                return
            }
            CaptureLog.note("no preview: \(Self.describe(preview))")
            preview.session = nil
            preview.session = session
            preview.connection.map(turnUpright)
            let isFixed = await isShowing(preview)
            CaptureLog.note("preview connected again, \(isFixed ? "shows" : "still black"): \(Self.describe(preview))")
        }

        /// Waits up to a second, for only sessions with several cameras promise a picture right after their start.
        @MainActor private func isShowing(_ preview: AVCaptureVideoPreviewLayer) async -> Bool
        {
            for _ in 0..<10
            {
                if preview.isPreviewing
                {
                    return true
                }
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            return preview.isPreviewing
        }

        @MainActor private static func describe(_ preview: AVCaptureVideoPreviewLayer) -> String
        {
            let connection = preview.connection.map { "connection enabled \($0.isEnabled), active \($0.isActive)" } ?? "no connection"
            return "\(connection), size \(preview.bounds.size), on screen \(preview.superlayer != nil)"
        }
    }
#endif
