import CoreGraphics
import Foundation
import simd

/// Photos and movies that show all directions at once, with longitude across and latitude down (equirectangular). Everything else works with
/// flat pictures, so each becomes the six sides of a cube around the camera.
enum Panorama {
    enum Side: Int, CaseIterable, Sendable {
        case front, right, back, left, up, down

        /// From directions in the panorama (x right, y down, z to its middle) to those in this side's own camera
        var turn: simd_float3x3 {
            let rows: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) = switch self {
            case .front: ([1, 0, 0], [0, 1, 0], [0, 0, 1])
            case .right: ([0, 0, -1], [0, 1, 0], [1, 0, 0])
            case .back: ([-1, 0, 0], [0, 1, 0], [0, 0, -1])
            case .left: ([0, 0, 1], [0, 1, 0], [-1, 0, 0])
            case .up: ([1, 0, 0], [0, 0, 1], [0, -1, 0])
            case .down: ([1, 0, 0], [0, 0, -1], [0, 1, 0])
            }
            return simd_float3x3(rows: [rows.0, rows.1, rows.2])
        }

        var name: String { "\(self)" }
    }

    /// Pixels along the edge of a side, so that its middle is as sharp as the panorama.
    static func edge(width: Int) -> Int { max(2, Int((Double(width) / .pi / 2).rounded()) * 2) }

    /// Whether a picture shows all directions. Few files say so, but it can be seen: such a picture is twice as wide as high, its left and right
    /// edges fit together, and its first and last rows each show a single point.
    static func isOne(width: Int, height: Int, small: () -> CGImage?) -> Bool {
        guard abs(width - 2 * height) <= 2, width >= 1000, let image = small() else { return false }
        let (w, h) = (256, 128)
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { return false }
        func gray(_ x: Int, _ y: Int) -> Float { let i = (y * w + x) * 4; return (Float(pixels[i]) + Float(pixels[i + 1]) + Float(pixels[i + 2])) / 3 }
        func step(_ a: Int, _ b: Int) -> Float { (0..<h).reduce(0) { $0 + abs(gray(a, $1) - gray(b, $1)) } / Float(h) }
        let usual = (0..<w - 1).map { step($0, $0 + 1) }.sorted()[w * 9 / 10]
        func spread(_ y: Int) -> Float {
            let row = (0..<w).map { gray($0, y) }, mean = row.reduce(0, +) / Float(w)
            return (row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(w)).squareRoot()
        }
        return step(0, w - 1) < 2 * usual + 2 && spread(0) < 16 && spread(h - 1) < 16
    }

    /// One side of a small panorama, to show.
    static func show(_ side: Side, of image: CGImage, edge: Int) -> CGImage? {
        let (w, h) = (image.width, image.height), space = CGColorSpace(name: CGColorSpace.sRGB)!, info = CGImageAlphaInfo.noneSkipLast.rawValue
        var from = [UInt32](repeating: 0, count: w * h), to = [UInt32](repeating: 0, count: edge * edge)
        from.withUnsafeMutableBytes { CGContext(data: $0.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space, bitmapInfo: info)?.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h)) }
        let turn = side.turn.transpose
        for y in 0..<edge {
            for x in 0..<edge {
                let d = turn * SIMD3((Float(x) + 0.5) / Float(edge) * 2 - 1, (Float(y) + 0.5) / Float(edge) * 2 - 1, 1)
                let u = (atan2(d.x, d.z) / (2 * .pi) + 0.5) * Float(w), v = (atan2(d.y, simd_length(SIMD2(d.x, d.z))) / .pi + 0.5) * Float(h)
                to[y * edge + x] = from[min(Int(v), h - 1) * w + min(Int(u), w - 1)]
            }
        }
        return to.withUnsafeMutableBytes { CGContext(data: $0.baseAddress, width: edge, height: edge, bitsPerComponent: 8, bytesPerRow: edge * 4, space: space, bitmapInfo: info)?.makeImage() }
    }
}
