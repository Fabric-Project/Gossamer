import CoreGraphics
import Foundation
import ImageIO

/// 8-bit pixels exactly as stored in the file: no color conversion, because training compares raw values.
public struct Photo: Sendable
{
    public let width, height: Int
    /// Row-major RGBA. Alpha is unused.
    public let rgba: [UInt8]

    public init(width: Int, height: Int, rgba: [UInt8])
    {
        precondition(rgba.count == width * height * 4)
        self.width = width
        self.height = height
        self.rgba = rgba
    }

    public init(contentsOf url: URL) throws
    {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else
        {
            throw GossamerError.scene("cannot read \(url.path)")
        }
        // Drawing in the image's own color space copies the stored values.
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard
                let context = CGContext(
                    data: bytes.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
                    bytesPerRow: image.width * 4, space: space,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else
            {
                return false
            }
            context.setBlendMode(.copy)
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        guard drawn else
        {
            throw GossamerError.scene("cannot decode \(url.path)")
        }
        self.init(width: image.width, height: image.height, rgba: pixels)
    }

    public func writePNG(to url: URL) throws
    {
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
            let image = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)
        else
        {
            throw GossamerError.scene("cannot write \(url.path)")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else
        {
            throw GossamerError.scene("cannot write \(url.path)")
        }
    }

    /// Reads only the file header.
    static func size(of url: URL) throws -> SIMD2<Int>
    {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = info[kCGImagePropertyPixelWidth] as? Int, let height = info[kCGImagePropertyPixelHeight] as? Int
        else
        {
            throw GossamerError.scene("cannot read \(url.path)")
        }
        return SIMD2(width, height)
    }
}
