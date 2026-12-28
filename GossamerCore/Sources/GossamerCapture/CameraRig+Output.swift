#if os(iOS)
    import AVFoundation

    extension CameraRig
    {
        public struct Output
        {
            public var video: (CMSampleBuffer, _ lens: Int) -> Void
            public var depth: (CVPixelBuffer, CMTime) -> Void
            public var sound: (CMSampleBuffer) -> Void
            public init(
                video: @escaping (CMSampleBuffer, Int) -> Void, depth: @escaping (CVPixelBuffer, CMTime) -> Void,
                sound: @escaping (CMSampleBuffer) -> Void
            )
            {
                self.video = video
                self.depth = depth
                self.sound = sound
            }
        }
    }
#endif
