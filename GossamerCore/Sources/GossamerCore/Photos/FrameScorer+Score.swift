import AVFoundation
import CoreVideo
import Metal

extension FrameScorer
{
    struct Score
    {
        /// How far the picture moved since the last frame, in widths
        var movement: Float
        var sharpness: Float
    }
}
