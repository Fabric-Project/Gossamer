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
