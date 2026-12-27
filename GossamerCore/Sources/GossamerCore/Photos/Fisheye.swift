import CoreGraphics
import Foundation
import simd

/// A lens that shows so much that no flat picture could hold it. How far a detail is from the center tells its angle, not the tangent of it:
/// `focal` pixels per radian, bent by `distortion` (COLMAP's RADIAL_FISHEYE model).
public struct Fisheye: Sendable, Equatable {
    /// Of the upright photo
    public var width, height: Int
    public var focal, center: SIMD2<Float>
    public var distortion = Distortion()
    /// Where the photo shows something, if that is a circle
    var middle = SIMD2<Float>.zero
    var radius = Float.infinity

    /// Farther to the side than any lens sees
    private static let widest: Float = 2.6

    /// Where the photo shows what lies in direction `d` (x right, y down, z ahead).
    func project(_ d: SIMD3<Float>) -> SIMD2<Float> {
        let across = SIMD2(d.x, d.y), far = simd_length(across)
        return distortion.apply(far > 1e-9 ? across * (atan2(far, d.z) / far) : .zero) * focal + center
    }

    /// The direction of what the photo shows at `p`.
    func ray(_ p: SIMD2<Float>) -> SIMD3<Float> {
        let angles = distortion.undo((p - center) / focal), angle = simd_length(angles)
        return SIMD3(angle > 1e-9 ? angles * (sin(angle) / angle) : angles, cos(angle))
    }

    /// Whether the photo shows direction `d`, at least `margin` pixels from where it ends.
    func sees(_ d: SIMD3<Float>, margin: Float = 0) -> Bool {
        let angle = atan2(simd_length(SIMD2(d.x, d.y)), d.z), r2 = angle * angle
        guard angle < Self.widest, 1 + r2 * (3 * distortion.k1 + r2 * 5 * distortion.k2) > 0.1 else { return false }
        let p = project(d)
        return p.x >= margin && p.y >= margin && p.x <= Float(width) - margin && p.y <= Float(height) - margin && simd_distance(p, middle) <= radius - margin
    }

    func scaled(_ s: Float) -> Fisheye {
        var copy = self
        (copy.focal, copy.center, copy.middle, copy.radius) = (focal * s, center * s, middle * s, radius * s)
        (copy.width, copy.height) = (Int((Float(width) * s).rounded()), Int((Float(height) * s).rounded()))
        return copy
    }

    // MARK: Before the lens is solved

    /// About right for a photo of this size. `circle` is where it shows something, and `focal35` what the file says its focal length would be on a
    /// full-frame camera, or 0.
    init(width: Int, height: Int, circle: Circle? = nil, focal35: Double = 0) {
        (self.width, self.height) = (width, height)
        let diagonal = simd_length(SIMD2(Float(width), Float(height)))
        if let circle {
            (middle, radius) = (circle.middle, circle.radius * 0.985) // Its rim is blurred
            (focal, center) = (SIMD2(repeating: circle.radius / 1.66), circle.middle) // Most show about 190 degrees
        } else {
            let angle = focal35 > 0 ? min(max(43.27 / 2 / Float(focal35), 0.9), 1.75) : 1.35 // From the center to a corner
            (focal, center) = (SIMD2(repeating: diagonal / 2 / angle), SIMD2(Float(width), Float(height)) / 2)
        }
    }

    struct Circle: Equatable {
        var middle: SIMD2<Float>
        var radius: Float

        init(middle: SIMD2<Float>, radius: Float) { (self.middle, self.radius) = (middle, radius) }

        /// Finds the bright circle on black that some fisheye lenses leave. In units of the photo's width. Nil if there is none.
        init?(in image: CGImage) {
            let w = 384, h = max(1, Int((Double(w) * Double(image.height) / Double(image.width)).rounded()))
            guard let pixels = image.gray(width: w, height: h) else { return nil }
            func at(_ x: Int, _ y: Int) -> Float { pixels[y * w + x] }
            // Corners are black, though compression leaves some noise.
            let corner = max(3, min(w, h) / 24)
            for (x0, y0) in [(0, 0), (w - corner, 0), (0, h - corner), (w - corner, h - corner)] {
                var sum: Float = 0
                for y in y0..<y0 + corner { for x in x0..<x0 + corner { sum += at(x, y) } }
                guard sum / Float(corner * corner) < 14 else { return nil }
            }
            // Coming from outside along each row and column, where the picture starts
            var edge: [SIMD2<Float>] = []
            func scan(_ count: Int, _ value: (Int) -> Float, _ point: (Float) -> SIMD2<Float>) {
                guard let first = (0..<count - 2).first(where: { value($0) > 24 && value($0 + 1) > 24 && value($0 + 2) > 24 }), first > 1 else { return }
                edge.append(point(Float(first)))
            }
            for y in stride(from: 1, to: h - 1, by: 2) {
                scan(w / 2, { at($0, y) }) { [$0, Float(y) + 0.5] }
                scan(w / 2, { at(w - 1 - $0, y) }) { [Float(w) - $0, Float(y) + 0.5] }
            }
            for x in stride(from: 1, to: w - 1, by: 2) {
                scan(h / 2, { at(x, $0) }) { [Float(x) + 0.5, $0] }
                scan(h / 2, { at(x, h - 1 - $0) }) { [Float(x) + 0.5, Float(h) - $0] }
            }
            guard edge.count >= 60 else { return nil }
            // The circle most of them agree on. Dark things at the rim put some too far inside.
            var random = SeededRandom(state: 1), best: (middle: SIMD2<Float>, radius: Float, count: Int) = (.zero, 0, 0)
            func agree(_ m: SIMD2<Float>, _ r: Float) -> [SIMD2<Float>] { edge.filter { abs(simd_distance($0, m) - r) < 1.5 } }
            for _ in 0..<300 {
                let a = edge.randomElement(using: &random)!, b = edge.randomElement(using: &random)! - a, c = edge.randomElement(using: &random)! - a
                let d = 2 * (b.x * c.y - b.y * c.x)
                guard abs(d) > 100 else { continue }
                let m = SIMD2(c.y * simd_length_squared(b) - b.y * simd_length_squared(c), b.x * simd_length_squared(c) - c.x * simd_length_squared(b)) / d, r = simd_length(m)
                guard r > Float(min(w, h)) * 0.35, r < Float(max(w, h)) * 0.6 else { continue }
                let count = agree(m + a, r).count
                if count > best.count { best = (m + a, r, count) }
            }
            let own = agree(best.middle, best.radius), sides = Set(own.map { SIMD2($0.x < best.middle.x ? 0 : 1, $0.y < best.middle.y ? 0 : 1) })
            guard own.count * 2 > edge.count, sides.count == 4 else { return nil }
            (middle, radius) = (best.middle / Float(w), best.radius / Float(w))
        }
    }

    // MARK: Flat pictures

    /// The flat pictures that together show what this lens saw: the front of a cube around the camera, and what is needed of the other sides. All are as
    /// sharp as the middle of the photo.
    func cuts() -> [Cut] {
        var wide = self // The guess may be off, so leave some room
        wide.focal *= 0.9
        let pixels = (focal.x + focal.y) / 2, most: Float = 1.35
        func reaches(_ d: SIMD2<Float>) -> Bool { wide.sees(SIMD3(d * most, 1)) || wide.sees(SIMD3(-d * most, 1)) }
        // A front that is a little larger saves narrow sides.
        let limit = SIMD2(reaches([1, 0]) ? 1 : most, reaches([0, 1]) ? 1 : most)
        var result: [Cut] = []
        for side in Panorama.Side.allCases where side != .back {
            let isAcross = side == .left || side == .right, isAlong = side == .up || side == .down
            if isAcross && limit.x > 1 || isAlong && limit.y > 1 { continue }
            let own = SIMD2(isAcross ? 1 : limit.x, isAlong ? 1 : limit.y), n = 96, back = side.turn.transpose
            var (low, high) = (SIMD2<Float>(repeating: 9), SIMD2<Float>(repeating: -9))
            for y in 0...n { for x in 0...n {
                let at = (SIMD2(Float(x), Float(y)) / Float(n) * 2 - 1) * own
                if wide.sees(back * SIMD3(at, 1)) { (low, high) = (simd_min(low, at), simd_max(high, at)) }
            } }
            guard high.x > low.x, high.y > low.y, (high.x - low.x) * (high.y - low.y) > 0.2 else { continue }
            let size = SIMD2<Int>(((high - low) * pixels / 2).rounded(.up)) &* 2
            result.append(Cut(side: side, width: size.x, height: size.y, focal: pixels, center: -low * pixels, largest: 0, fisheye: self))
        }
        let largest = result.map { max($0.width, $0.height) }.max() ?? 0
        for i in result.indices { result[i].largest = largest }
        return result
    }
}

/// A flat picture made from part of a panorama or fisheye photo.
struct Cut: Sendable, Equatable {
    var side: Panorama.Side
    var width, height: Int
    var focal: Float
    var center: SIMD2<Float>
    /// Longest side of the largest picture from the same photo, so that all can be resized alike
    var largest: Int
    /// The lens as guessed, or nil for panoramas
    var fisheye: Fisheye?
}

extension CGImage {
    /// Row by row, 0...255
    func gray(width w: Int, height h: Int) -> [Float]? {
        rgbx(width: w, height: h).map { pixels in (0..<w * h).map { i in (Float(pixels[i * 4]) + Float(pixels[i * 4 + 1]) + Float(pixels[i * 4 + 2])) / 3 } }
    }

    func rgbx(width w: Int, height h: Int) -> [UInt8]? {
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(self, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return drawn ? pixels : nil
    }
}
