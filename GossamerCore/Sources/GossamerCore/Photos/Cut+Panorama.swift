import CoreGraphics
import Foundation
import simd

extension Cut
{
    /// The picture at a small size, from the whole photo at a small size.
    func show(_ image: CGImage, longestSide: Int) -> CGImage?
    {
        let scale = min(1, Float(longestSide) / Float(max(width, height)))
        let (w, h) = (image.width, image.height)
        let wide = max(1, Int(Float(width) * scale))
        let high = max(1, Int(Float(height) * scale))
        guard let from = image.rgbx(width: w, height: h) else
        {
            return nil
        }
        var to = [UInt8](repeating: 0, count: wide * high * 4)
        let turn = side.turn.transpose
        let lens = fisheye.map { $0.scaled(Float(w) / Float($0.width)) }
        for y in 0..<high
        {
            for x in 0..<wide
            {
                let d = turn * SIMD3((SIMD2(Float(x) + 0.5, Float(y) + 0.5) / scale - center) / focal, 1)
                if let lens, !lens.sees(d)
                {
                    continue
                }
                let at =
                    lens?.project(d)
                    ?? SIMD2(
                        (atan2(d.x, d.z) / (2 * .pi) + 0.5) * Float(w), (atan2(d.y, simd_length(SIMD2(d.x, d.z))) / .pi + 0.5) * Float(h))
                let i = (min(max(Int(at.y), 0), h - 1) * w + min(max(Int(at.x), 0), w - 1)) * 4
                for c in 0..<4
                {
                    to[(y * wide + x) * 4 + c] = from[i + c]
                }
            }
        }
        return to.withUnsafeMutableBytes {
            CGContext(
                data: $0.baseAddress, width: wide, height: high, bitsPerComponent: 8, bytesPerRow: wide * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
        }
    }
}
