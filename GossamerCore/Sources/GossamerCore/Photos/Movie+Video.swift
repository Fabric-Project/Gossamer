import AVFoundation

extension Movie
{
    struct Video
    {
        var track: AVAssetTrack
        var size: CGSize
        /// In seconds
        var length: Double
        /// Frames per second
        var rate: Double
    }
}
