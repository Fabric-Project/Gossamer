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

    /// Whether a picture shows all directions. Not all files say so, but it can be seen: such a picture is twice as wide as high, its left and right
    /// edges fit together, and its first and last rows each show a single point.
    static func isOne(width: Int, height: Int, small image: CGImage) -> Bool {
        guard abs(width - 2 * height) <= 2, width >= 1000 else { return false }
        let (w, h) = (256, 128)
        guard let pixels = image.gray(width: w, height: h) else { return false }
        func gray(_ x: Int, _ y: Int) -> Float { pixels[y * w + x] }
        func step(_ a: Int, _ b: Int) -> Float { (0..<h).reduce(0) { $0 + abs(gray(a, $1) - gray(b, $1)) } / Float(h) }
        let usual = (0..<w - 1).map { step($0, $0 + 1) }.sorted()[w * 9 / 10]
        func spread(_ y: Int) -> Float {
            let row = (0..<w).map { gray($0, y) }, mean = row.reduce(0, +) / Float(w)
            return (row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(w)).squareRoot()
        }
        return step(0, w - 1) < 2 * usual + 2 && spread(0) < 16 && spread(h - 1) < 16
    }

    static func cuts(width: Int) -> [Cut] {
        let edge = edge(width: width), half = Float(edge) / 2
        return Side.allCases.map { Cut(side: $0, width: edge, height: edge, focal: half, center: [half, half], largest: edge, fisheye: nil) }
    }
}

extension Cut {
    /// The picture at a small size, from the whole photo at a small size.
    func show(_ image: CGImage, longestSide: Int) -> CGImage? {
        let scale = min(1, Float(longestSide) / Float(max(width, height))), (w, h) = (image.width, image.height)
        let (wide, high) = (max(1, Int(Float(width) * scale)), max(1, Int(Float(height) * scale)))
        guard let from = image.rgbx(width: w, height: h) else { return nil }
        var to = [UInt8](repeating: 0, count: wide * high * 4)
        let turn = side.turn.transpose, lens = fisheye.map { $0.scaled(Float(w) / Float($0.width)) }
        for y in 0..<high {
            for x in 0..<wide {
                let d = turn * SIMD3((SIMD2(Float(x) + 0.5, Float(y) + 0.5) / scale - center) / focal, 1)
                if let lens, !lens.sees(d) { continue }
                let at = lens?.project(d) ?? SIMD2((atan2(d.x, d.z) / (2 * .pi) + 0.5) * Float(w), (atan2(d.y, simd_length(SIMD2(d.x, d.z))) / .pi + 0.5) * Float(h))
                let i = (min(max(Int(at.y), 0), h - 1) * w + min(max(Int(at.x), 0), w - 1)) * 4
                for c in 0..<4 { to[(y * wide + x) * 4 + c] = from[i + c] }
            }
        }
        return to.withUnsafeMutableBytes { CGContext(data: $0.baseAddress, width: wide, height: high, bitsPerComponent: 8, bytesPerRow: wide * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                                     bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage() }
    }
}
