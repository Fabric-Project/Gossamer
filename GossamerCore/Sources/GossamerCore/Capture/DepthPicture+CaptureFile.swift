import AVFoundation
import CoreGraphics
import GossamerTracking
import Synchronization
import simd

extension DepthPicture
{
    /// What LiDAR just measured, from half floats
    public init(_ pixels: CVPixelBuffer)
    {
        self = CaptureFile.picture(pixels, .zero)
    }
}
