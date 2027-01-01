#if os(iOS)
    import AVFoundation

    extension CameraRig
    {
        /// iOS says only after a moment that a camera has begun to adjust.
        private static let quickest = 0.3
        /// Some scenes never get sharp, such as a white wall.
        private static let longest = 3.0

        // MARK: Following the scene

        /// Lets focus, exposure and white balance follow the scene.
        public func followScene()
        {
            setup.async { [self] in
                wish += 1
                isHeld = false
                change(Self.follow)
            }
        }

        static func follow(_ device: AVCaptureDevice)
        {
            aim(device, at: CGPoint(x: 0.5, y: 0.5), prefersFaces: true)
            set(device, bias: 0)
            if device.isFocusModeSupported(.continuousAutoFocus)
            {
                device.focusMode = .continuousAutoFocus
            }
            if device.isExposureModeSupported(.continuousAutoExposure)
            {
                device.exposureMode = .continuousAutoExposure
            }
            followWhite(device)
        }

        private static func followWhite(_ device: AVCaptureDevice)
        {
            if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance)
            {
                device.whiteBalanceMode = .continuousAutoWhiteBalance
            }
        }

        // MARK: Aiming

        /// Focuses and exposes once for a place of the main camera's picture, then stays like that. `done` is always called, on another thread.
        ///
        /// `point` is as `AVCaptureDevice.focusPointOfInterest` wants it, see `place`.
        public func aim(at point: CGPoint, bias: Float, _ done: @escaping @Sendable () -> Void)
        {
            setup.async { [self] in
                wish += 1
                isHeld = true
                let main = devices.first
                change { device in
                    Self.aim(device, at: main.map { Self.place(point, of: $0, in: device) } ?? point, prefersFaces: false)
                    Self.set(device, bias: bias)
                    Self.adjustOnce(device)
                }
                settle(wish, from: .now() + Self.quickest, until: .now() + Self.longest) { [self] isCurrent in
                    if isCurrent
                    {
                        change(Self.hold)
                    }
                    done()
                }
            }
        }

        /// Makes the picture brighter or darker, and leaves focus alone.
        public func expose(bias: Float, _ done: @escaping @Sendable () -> Void)
        {
            setup.async { [self] in
                change { Self.set($0, bias: bias) }
                settle(wish, from: .now() + Self.quickest, until: .now() + Self.longest) { _ in done() }
            }
        }

        /// Where the main camera's preview shows what is at `point` of its layer
        @MainActor public func place(ofPreview point: CGPoint) -> CGPoint
        {
            previews.first?.captureDevicePointConverted(fromLayerPoint: point) ?? CGPoint(x: 0.5, y: 0.5)
        }

        /// The same direction in the picture of a camera next to it, which sees more or less of the scene
        private static func place(_ point: CGPoint, of main: AVCaptureDevice, in other: AVCaptureDevice) -> CGPoint
        {
            func reach(_ device: AVCaptureDevice) -> Double
            {
                tan(Double(device.activeFormat.videoFieldOfView) * .pi / 360)
            }
            guard other !== main, reach(main) > 0, reach(other) > 0 else
            {
                return point
            }
            let scale = reach(main) / reach(other)
            func moved(_ x: CGFloat) -> CGFloat
            {
                min(max(0.5 + (x - 0.5) * scale, 0), 1)
            }
            return CGPoint(x: moved(point.x), y: moved(point.y))
        }

        /// Has no effect until the modes are set again. Faces would win over the place that someone chose.
        private static func aim(_ device: AVCaptureDevice, at point: CGPoint, prefersFaces: Bool)
        {
            if device.isFocusPointOfInterestSupported
            {
                device.focusPointOfInterest = point
            }
            if device.isExposurePointOfInterestSupported
            {
                device.exposurePointOfInterest = point
            }
            if device.isFocusModeSupported(.continuousAutoFocus)
            {
                device.automaticallyAdjustsFaceDrivenAutoFocusEnabled = prefersFaces
                if !prefersFaces
                {
                    device.isFaceDrivenAutoFocusEnabled = false
                }
            }
            if device.isExposureModeSupported(.continuousAutoExposure)
            {
                device.automaticallyAdjustsFaceDrivenAutoExposureEnabled = prefersFaces
                if !prefersFaces
                {
                    device.isFaceDrivenAutoExposureEnabled = false
                }
            }
        }

        private static func set(_ device: AVCaptureDevice, bias: Float)
        {
            let possible = min(max(bias, device.minExposureTargetBias), device.maxExposureTargetBias)
            if possible != device.exposureTargetBias
            {
                device.setExposureTargetBias(possible)
            }
        }

        private static func adjustOnce(_ device: AVCaptureDevice)
        {
            if let mode = [.autoFocus, .continuousAutoFocus].first(where: device.isFocusModeSupported)
            {
                device.focusMode = mode
            }
            if let mode = [.autoExpose, .continuousAutoExposure].first(where: device.isExposureModeSupported)
            {
                device.exposureMode = mode
            }
        }

        // MARK: Staying like that

        /// Keeps focus, exposure and white balance as they are for a take, once cameras have settled, or after so many seconds.
        public func lock(within seconds: Double)
        {
            setup.async { [self] in
                settle(wish, from: .now(), until: .now() + seconds) { [self] isCurrent in
                    guard isCurrent else
                    {
                        return
                    }
                    change { device in
                        Self.hold(device)
                        if device.isWhiteBalanceModeSupported(.locked)
                        {
                            device.whiteBalanceMode = .locked
                        }
                    }
                }
            }
        }

        /// After a take. What was aimed at before it stays.
        public func unlock()
        {
            setup.async { [self] in
                wish += 1
                change(isHeld ? Self.followWhite : Self.follow)
            }
        }

        private static func hold(_ device: AVCaptureDevice)
        {
            if device.isFocusModeSupported(.locked)
            {
                device.focusMode = .locked
            }
            if device.isExposureModeSupported(.locked)
            {
                device.exposureMode = .locked
            }
        }

        // MARK: Both

        private func change(_ body: (AVCaptureDevice) -> Void)
        {
            for device in devices where (try? device.lockForConfiguration()) != nil
            {
                body(device)
                device.unlockForConfiguration()
            }
        }

        /// Waits on `setup`, without blocking it, until no camera adjusts anything. Tells whether that is still wanted.
        private func settle(
            _ number: Int, from earliest: DispatchTime, until latest: DispatchTime, _ done: @escaping @Sendable (_ isCurrent: Bool) -> Void
        )
        {
            guard number == wish else
            {
                done(false)
                return
            }
            let isAdjusting = devices.contains { $0.isAdjustingFocus || $0.isAdjustingExposure }
            guard .now() < earliest || isAdjusting && .now() < latest else
            {
                done(true)
                return
            }
            setup.asyncAfter(deadline: .now() + 0.05) { [self] in settle(number, from: earliest, until: latest, done) }
        }
    }
#endif
