#if os(iOS)
    import AVFoundation
    import GossamerCore

    extension CameraRig
    {
        /// What runs, which may be less than what was asked for
        public struct Description: Sendable, Equatable
        {
            public var lenses: [CaptureInfo.Lens]
            /// The sizes that each lens could record at this frame rate, largest first
            public var offered: [[PictureSize]] = []
            public var depthWidth: Int32 = 0, depthHeight: Int32 = 0
            public var frameRate: Int
            /// LiDAR never measures more often than 30 times a second.
            public var depthRate: Int { min(frameRate, 30) }
            public var hasSound: Bool
            public var pixelFormat: String
            /// Shares of what the phone can do. Above 1, it can't keep it up for long.
            public var hardwareCost, pressureCost: Float
            public var depth: CMVideoDimensions? { depthWidth > 0 ? CMVideoDimensions(width: depthWidth, height: depthHeight) : nil }
        }
    }
#endif
