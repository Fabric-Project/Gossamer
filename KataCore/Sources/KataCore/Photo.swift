import CoreGraphics
import Foundation
import ImageIO

/// 8-bit pixels exactly as stored in the file: no color conversion, because training compares raw values.
public struct Photo: Sendable {
    public let width, height: Int
    /// Row-major RGBA. Alpha is unused.
    public let rgba: [UInt8]

    public init(width: Int, height: Int, rgba: [UInt8]) {
        precondition(rgba.count == width * height * 4)
        self.width = width
        self.height = height
        self.rgba = rgba
    }

    public init(contentsOf url: URL) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw KataError.scene("cannot read \(url.path)") }
        // Drawing in the image's own color space copies the stored values.
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
                                          bytesPerRow: image.width * 4, space: space,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.setBlendMode(.copy)
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        guard drawn else { throw KataError.scene("cannot decode \(url.path)") }
        self.init(width: image.width, height: image.height, rgba: pixels)
    }

    public func writePNG(to url: URL) throws {
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)
        else { throw KataError.scene("cannot write \(url.path)") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw KataError.scene("cannot write \(url.path)") }
    }

    /// Reads only the file header.
    static func size(of url: URL) throws -> SIMD2<Int> {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = info[kCGImagePropertyPixelWidth] as? Int, let height = info[kCGImagePropertyPixelHeight] as? Int
        else { throw KataError.scene("cannot read \(url.path)") }
        return SIMD2(width, height)
    }

    /// Shrinks with a triangle filter as wide as the scale, like PyTorch's antialiased bilinear resize.
    public func downscaled(by scale: Int) -> Photo {
        func size(_ n: Int) -> Int { max(1, Int((Double(n) / Double(scale)).rounded(.toNearestOrEven))) }
        let w = size(width), h = size(height)
        let columns = Self.filter(from: width, to: w), rows = Self.filter(from: height, to: h)
        var narrow = [Float](repeating: 0, count: w * height * 3)
        for y in 0..<height {
            for (x, taps) in columns.enumerated() {
                for (k, weight) in taps.weights.enumerated() {
                    let from = (y * width + taps.first + k) * 4
                    for c in 0..<3 { narrow[(y * w + x) * 3 + c] += weight * Float(rgba[from + c]) }
                }
            }
        }
        var output = [UInt8](repeating: 255, count: w * h * 4)
        for (y, taps) in rows.enumerated() {
            for x in 0..<w {
                for c in 0..<3 {
                    var sum: Float = 0
                    for (k, weight) in taps.weights.enumerated() { sum += weight * narrow[((taps.first + k) * w + x) * 3 + c] }
                    output[(y * w + x) * 4 + c] = UInt8(min(max(sum + 0.5, 0), 255))
                }
            }
        }
        return Photo(width: w, height: h, rgba: output)
    }

    private static func filter(from input: Int, to output: Int) -> [(first: Int, weights: [Float])] {
        let scale = Double(input) / Double(output), support = max(scale, 1)
        return (0..<output).map { i in
            let center = (Double(i) + 0.5) * scale
            let first = max(0, Int(center - support + 0.5)), end = min(input, Int(center + support + 0.5))
            let weights = (first..<end).map { max(0, 1 - abs((Double($0) + 0.5 - center) / support)) }
            let sum = weights.reduce(0, +)
            return (first, weights.map { Float($0 / sum) })
        }
    }
}
