import CoreGraphics
import Foundation
import ImageIO

@testable import GossamerCore

extension Photo
{
    /// Exactly these pixels, as a PNG in the temporary folder
    func save() throws -> URL
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).png")
        var bytes = rgba
        let image = bytes.withUnsafeMutableBytes {
            CGContext(
                data: $0.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
        }
        guard let image, let file = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else
        {
            throw GossamerError.scene("no picture")
        }
        CGImageDestinationAddImage(file, image, nil)
        guard CGImageDestinationFinalize(file) else
        {
            throw GossamerError.scene("the picture can't be saved")
        }
        return url
    }
}
