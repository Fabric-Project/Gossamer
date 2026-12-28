#if os(iOS)
    import AVFoundation
    import GossamerCore
    import simd

    extension CameraRig
    {
        /// Connects cameras and formats that go together.
        func configure(_ settings: RigSettings) throws -> Description
        {
            let (plan, chosen) = try choose(settings)
            session.beginConfiguration()
            do
            {
                defer { session.commitConfiguration() }
                try connect(plan, chosen, settings)
            }
            deliver()
            readTurns = chosen.first.map(Self.turnReader)
            observe()
            return describe(plan, settings)
        }

        private static func turnReader(_ device: AVCaptureDevice) -> () -> Int
        {
            guard #available(iOS 17, *) else
            {
                let watch = GravityWatch()
                return { watch.quarterTurns }
            }
            let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
            return { Int((coordinator.videoRotationAngleForHorizonLevelCapture / 90).rounded()) % 4 }
        }

        private func choose(_ settings: RigSettings) throws -> (plan: CameraPlan, devices: [AVCaptureDevice])
        {
            let search = AVCaptureDevice.DiscoverySession(deviceTypes: Self.types.map(\.1), mediaType: .video, position: .back)
            let together =
                session is AVCaptureMultiCamSession ? search.supportedMultiCamDeviceSets.map { Set($0.compactMap(Self.kind)) } : []
            let available = Set(search.devices.compactMap(Self.kind))
            guard let plan = CameraPlan.choose(second: settings.second, available: available, together: together) else
            {
                throw Failure.noCamera
            }
            let kinds = [plan.first, plan.second].compactMap { $0 }
            return (plan, kinds.compactMap { kind in search.devices.first { Self.kind($0) == kind } })
        }

        private static func kind(_ device: AVCaptureDevice) -> CameraPlan.Kind?
        {
            types.first { $0.1 == device.deviceType }?.0
        }

        private func connect(_ plan: CameraPlan, _ chosen: [AVCaptureDevice], _ settings: RigSettings) throws
        {
            disconnect()
            devices = chosen
            if !(session is AVCaptureMultiCamSession)
            {
                session.sessionPreset = .inputPriority
            }
            session.automaticallyConfiguresCaptureDeviceForWideColor = false
            session.automaticallyConfiguresApplicationAudioSession = false
            let inputs = try chosen.map { try AVCaptureDeviceInput(device: $0) }
            for (input, preview) in zip(inputs, previews)
            {
                try connect(input, preview)
            }
            if plan.first == .lidar
            {
                connectDepth(inputs[0])
            }
            addMicrophone()
            try chooseFormats(inputs, rate: settings.frameRate)
            for (output, device) in zip(videoOutputs, chosen)
            {
                output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Self.pixelFormat(output)]
                try prepare(device, settings)
            }
        }

        private func disconnect()
        {
            session.connections.forEach(session.removeConnection)
            session.inputs.forEach(session.removeInput)
            session.outputs.forEach(session.removeOutput)
            videoOutputs = []
            depthOutput = nil
            soundOutput = nil
            synchronizer = nil
        }

        private func connect(_ input: AVCaptureDeviceInput, _ preview: AVCaptureVideoPreviewLayer) throws
        {
            guard session.canAddInput(input) else
            {
                throw Failure.tooMuch
            }
            session.addInputWithNoConnections(input)
            let ports = input.ports(for: .video, sourceDeviceType: input.device.deviceType, sourceDevicePosition: .back)
            guard let port = ports.first else
            {
                throw Failure.noCamera
            }
            let output = AVCaptureVideoDataOutput()
            // Late frames wait for the encoder instead of being thrown away. All this app does with one is to hand it on.
            output.alwaysDiscardsLateVideoFrames = false
            guard session.canAddOutput(output) else
            {
                throw Failure.tooMuch
            }
            session.addOutputWithNoConnections(output)
            try connect(port, output)
            videoOutputs.append(output)
            connect(port, preview)
        }

        private func connect(_ port: AVCaptureInput.Port, _ output: AVCaptureVideoDataOutput) throws
        {
            let connection = AVCaptureConnection(inputPorts: [port], output: output)
            guard session.canAddConnection(connection) else
            {
                throw Failure.tooMuch
            }
            session.addConnection(connection)
            // Both would change what a pixel stands for.
            if connection.isVideoStabilizationSupported
            {
                connection.preferredVideoStabilizationMode = .off
            }
            if connection.isCameraIntrinsicMatrixDeliverySupported
            {
                connection.isCameraIntrinsicMatrixDeliveryEnabled = true
            }
        }

        private func connect(_ port: AVCaptureInput.Port, _ preview: AVCaptureVideoPreviewLayer)
        {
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
        func turnUpright(_ connection: AVCaptureConnection)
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

        private func connectDepth(_ input: AVCaptureDeviceInput)
        {
            let ports = input.ports(for: .depthData, sourceDeviceType: input.device.deviceType, sourceDevicePosition: .back)
            let output = AVCaptureDepthDataOutput()
            output.isFilteringEnabled = false // Holes filled in with guesses are worse than holes.
            output.alwaysDiscardsLateDepthData = false
            guard let port = ports.first, session.canAddOutput(output) else
            {
                return
            }
            session.addOutputWithNoConnections(output)
            let connection = AVCaptureConnection(inputPorts: [port], output: output)
            guard session.canAddConnection(connection) else
            {
                session.removeOutput(output)
                return
            }
            session.addConnection(connection)
            depthOutput = output
            queue.async { [self] in
                bend = nil
                depthIsAbsolute = nil
            }
        }

        private func addMicrophone()
        {
            guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized, let microphone = AVCaptureDevice.default(for: .audio),
                let input = try? AVCaptureDeviceInput(device: microphone)
            else
            {
                return
            }
            // Without the phone's own processing, which delays sound and changes it
            try? AVAudioSession.sharedInstance().setCategory(.playAndRecord, mode: .measurement, options: [.mixWithOthers])
            try? AVAudioSession.sharedInstance().setActive(true)
            let output = AVCaptureAudioDataOutput()
            guard session.canAddInput(input), session.canAddOutput(output) else
            {
                return
            }
            session.addInputWithNoConnections(input)
            session.addOutputWithNoConnections(output)
            guard
                let port = input.ports.first(where: { $0.mediaType == .audio && $0.sourceDevicePosition == .unspecified })
                    ?? input.ports.first(where: { $0.mediaType == .audio })
            else
            {
                return
            }
            let connection = AVCaptureConnection(inputPorts: [port], output: output)
            if session.canAddConnection(connection)
            {
                session.addConnection(connection)
                soundOutput = output
            }
        }

        private func deliver()
        {
            if let depthOutput
            {
                let both = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutputs[0], depthOutput])
                both.setDelegate(self, queue: queue)
                synchronizer = both
            }
            else
            {
                videoOutputs.first?.setSampleBufferDelegate(self, queue: queue)
            }
            videoOutputs.dropFirst().forEach { $0.setSampleBufferDelegate(self, queue: queue) }
            soundOutput?.setSampleBufferDelegate(self, queue: queue)
        }
    }
#endif
