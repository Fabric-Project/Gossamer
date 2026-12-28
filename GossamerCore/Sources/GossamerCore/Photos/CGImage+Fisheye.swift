import CoreGraphics
import Foundation
import simd

extension CGImage
{
    /// Row by row, 0...255
    func gray(width w: Int, height h: Int) -> [Float]?
    {
        rgbx(width: w, height: h).map { pixels in
            (0..<w * h).map { i in (Float(pixels[i * 4]) + Float(pixels[i * 4 + 1]) + Float(pixels[i * 4 + 2])) / 3 }
        }
    }

    func rgbx(width w: Int, height h: Int) -> [UInt8]?
    {
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard
                let context = CGContext(
                    data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                    space: CGColorSpace(name: CGColorSpace.sRGB)!,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else
            {
                return false
            }
            context.interpolationQuality = .high
            context.draw(self, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return drawn ? pixels : nil
    }
}
