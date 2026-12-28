#if os(macOS) // Moving splats are only made on Macs.
    import Foundation
    /// What a camera saw that took no part in training.
    public struct HeldOutFrame
    {
        public let movie: Int, image: PixelImage, camera: Camera
        let silhouette: VisualHull.Silhouette

        /// PSNR of a render where somebody moves, or nil if nobody does.
        public func movingPSNR(_ render: Photo) -> Double?
        {
            let photo = image.photo
            var sum = 0
            var count = 0
            for y in 0..<photo.height
            {
                let row = y * silhouette.height / photo.height * silhouette.width
                for x in 0..<photo.width where silhouette.mask[row + x * silhouette.width / photo.width] == 1
                {
                    let i = 4 * (y * photo.width + x)
                    for c in i..<i + 3
                    {
                        let d = Int(photo.rgba[c]) - Int(render.rgba[c])
                        sum += d * d
                    }
                    count += 3
                }
            }
            return count == 0 ? nil : 10 * log10(255 * 255 / max(Double(sum) / Double(count), 1e-3))
        }
    }
#endif
