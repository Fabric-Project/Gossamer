import CoreGraphics
import Foundation
import simd

/// Photos and movies that show all directions at once, with longitude across and latitude down (equirectangular). Everything else works with
/// flat pictures, so each becomes the six sides of a cube around the camera.
enum Panorama
{
    /// Pixels along the edge of a side, so that its middle is as sharp as the panorama.
    static func edge(width: Int) -> Int
    {
        max(2, Int((Double(width) / .pi / 2).rounded()) * 2)
    }

    /// Whether a picture shows all directions. Not all files say so, but it can be seen: such a picture is twice as wide as high, its left and right
    /// edges fit together, and its first and last rows each show a single point.
    static func isOne(width: Int, height: Int, small image: CGImage) -> Bool
    {
        guard abs(width - 2 * height) <= 2, width >= 1000 else
        {
            return false
        }
        let w = 256
        let h = 128
        guard let pixels = image.gray(width: w, height: h) else
        {
            return false
        }
        func gray(_ x: Int, _ y: Int) -> Float
        {
            pixels[y * w + x]
        }
        func step(_ a: Int, _ b: Int) -> Float
        {
            (0..<h).reduce(0) { $0 + abs(gray(a, $1) - gray(b, $1)) } / Float(h)
        }
        let usual = (0..<w - 1).map { step($0, $0 + 1) }.sorted()[w * 9 / 10]
        func spread(_ y: Int) -> Float
        {
            let row = (0..<w).map { gray($0, y) }
            let mean = row.reduce(0, +) / Float(w)
            return (row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(w)).squareRoot()
        }
        return step(0, w - 1) < 2 * usual + 2 && spread(0) < 16 && spread(h - 1) < 16
    }

    static func cuts(width: Int) -> [Cut]
    {
        let edge = edge(width: width)
        let half = Float(edge) / 2
        return Side.allCases.map {
            Cut(side: $0, width: edge, height: edge, focal: half, center: [half, half], largest: edge, fisheye: nil)
        }
    }
}
