import AVFoundation

extension MovieFrames
{
    /// What makes the pictures. They may be used from anywhere.
    struct Generators: @unchecked Sendable
    {
        let strip, single: AVAssetImageGenerator

        init(_ asset: AVAsset)
        {
            strip = Self.make(asset, 320)
            single = Self.make(asset, 900)
        }

        private static func make(_ asset: AVAsset, _ side: Double) -> AVAssetImageGenerator
        {
            let new = AVAssetImageGenerator(asset: asset)
            new.appliesPreferredTrackTransform = true
            new.dynamicRangePolicy = .forceSDR
            new.maximumSize = CGSize(width: side, height: side)
            return new
        }
    }
}
