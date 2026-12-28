import AVFoundation
import Metal
import Synchronization

extension Movie
{
    struct Frame
    {
        var time: CMTime
        /// How far the picture has moved since the start, in widths.
        var way: Float
        /// Only comparable between frames that show nearly the same.
        var sharpness: Float
    }
}
