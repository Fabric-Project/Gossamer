import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

/// A color space as a table of what its colors are in sRGB, which works for any profile.
enum ColorTable
{
    static let size = 65

    /// `size`³ RGBA colors, red fastest. Values outside 0...1 lie outside sRGB. Nil if the space matches sRGB.
    static func make(from space: CGColorSpace) -> [SIMD4<Float>]?
    {
        let n = size
        let count = n * n * n
        let step = 1 / Float(n - 1)
        var colors = (0..<count).map { SIMD4(Float($0 % n) * step, Float($0 / n % n) * step, Float($0 / n / n) * step, 1) }
        let original = colors
        let info = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.floatComponents.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue)
        let data = colors.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: data as CFData),
            let image = CGImage(
                width: n * n, height: n, bitsPerComponent: 32, bitsPerPixel: 128, bytesPerRow: n * n * 16, space: space,
                bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: false, intent: .relativeColorimetric)
        else
        {
            return nil
        }
        colors.withUnsafeMutableBytes { bytes in
            let context = CGContext(
                data: bytes.baseAddress, width: n * n, height: n, bitsPerComponent: 32, bytesPerRow: n * n * 16,
                space: CGColorSpace(name: CGColorSpace.extendedSRGB)!, bitmapInfo: info.rawValue)
            context?.setBlendMode(.copy)
            context?.interpolationQuality = .none
            context?.draw(image, in: CGRect(x: 0, y: 0, width: n * n, height: n))
        }
        let change = zip(colors, original).map {
            let d = $0 - $1
            return max(abs(d.x), abs(d.y), abs(d.z))
        }.max()!
        return change < 1 / 255 ? nil : colors
    }
}
