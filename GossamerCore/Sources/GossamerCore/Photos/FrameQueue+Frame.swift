#if os(macOS) // Only moving splats need it.
    import AVFoundation
    import Metal
    import Synchronization

    extension FrameQueue
    {
        struct Frame: Sendable
        {
            var photo: DecodedPhoto
            /// Seconds into the movie at which it really starts
            var start: Double
        }
    }
#endif
