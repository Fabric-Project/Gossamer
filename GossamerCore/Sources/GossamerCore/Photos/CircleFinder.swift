import CoreGraphics
import Foundation
import simd

/// Finds the bright circle on black that some fisheye lenses leave.
struct CircleFinder
{
    private let pixels: [Float]
    private let width: Int
    private let height: Int

    init?(_ image: CGImage)
    {
        width = 384
        height = max(1, Int((Double(width) * Double(image.height) / Double(image.width)).rounded()))
        guard let pixels = image.gray(width: width, height: height) else
        {
            return nil
        }
        self.pixels = pixels
    }

    /// In units of the photo's width. Nil if there is none.
    func circle() -> Fisheye.Circle?
    {
        guard hasBlackCorners() else
        {
            return nil
        }
        let edge = edgePoints()
        guard edge.count >= 60 else
        {
            return nil
        }
        let best = bestCircle(edge)
        let agreeing = Self.agreeing(edge, best)
        let sides = Set(agreeing.map { SIMD2($0.x < best.middle.x ? 0 : 1, $0.y < best.middle.y ? 0 : 1) })
        guard agreeing.count * 2 > edge.count, sides.count == 4 else
        {
            return nil
        }
        return Fisheye.Circle(middle: best.middle / Float(width), radius: best.radius / Float(width))
    }

    private func pixel(_ x: Int, _ y: Int) -> Float
    {
        pixels[y * width + x]
    }

    /// Corners are black, though compression leaves some noise.
    private func hasBlackCorners() -> Bool
    {
        let size = max(3, min(width, height) / 24)
        let corners = [(0, 0), (width - size, 0), (0, height - size), (width - size, height - size)]
        return corners.allSatisfy { left, top in
            let rows = (top..<top + size).map { y in (left..<left + size).reduce(Float(0)) { $0 + pixel($1, y) } }
            return rows.reduce(0, +) / Float(size * size) < 14
        }
    }

    /// Coming from outside along each row and column, where the picture starts
    private func edgePoints() -> [SIMD2<Float>]
    {
        var edge: [SIMD2<Float>] = []
        for y in stride(from: 1, to: height - 1, by: 2)
        {
            let row = Float(y) + 0.5
            edge += Self.firstBright(width / 2) { pixel($0, y) }.map { [[$0, row]] } ?? []
            edge += Self.firstBright(width / 2) { pixel(width - 1 - $0, y) }.map { [[Float(width) - $0, row]] } ?? []
        }
        for x in stride(from: 1, to: width - 1, by: 2)
        {
            let column = Float(x) + 0.5
            edge += Self.firstBright(height / 2) { pixel(x, $0) }.map { [[column, $0]] } ?? []
            edge += Self.firstBright(height / 2) { pixel(x, height - 1 - $0) }.map { [[column, Float(height) - $0]] } ?? []
        }
        return edge
    }

    /// The first of three bright pixels in a row, unless the picture starts right at the outside
    private static func firstBright(_ count: Int, _ value: (Int) -> Float) -> Float?
    {
        let first = (0..<count - 2).first { value($0) > 24 && value($0 + 1) > 24 && value($0 + 2) > 24 }
        return first.flatMap { $0 > 1 ? Float($0) : nil }
    }

    /// The circle most of them agree on. Dark things at the rim put some too far inside.
    private func bestCircle(_ edge: [SIMD2<Float>]) -> Fisheye.Circle
    {
        var random = SeededRandom(state: 1)
        var best = Fisheye.Circle(middle: .zero, radius: 0)
        var most = 0
        for _ in 0..<300
        {
            let points = (0..<3).map { _ in edge.randomElement(using: &random)! }
            guard let circle = Self.circle(through: points), circle.radius > Float(min(width, height)) * 0.35,
                circle.radius < Float(max(width, height)) * 0.6
            else
            {
                continue
            }
            let count = Self.agreeing(edge, circle).count
            if count > most
            {
                best = circle
                most = count
            }
        }
        return best
    }

    /// Nil if the three points are nearly on a line
    private static func circle(through points: [SIMD2<Float>]) -> Fisheye.Circle?
    {
        let b = points[1] - points[0]
        let c = points[2] - points[0]
        let d = 2 * (b.x * c.y - b.y * c.x)
        guard abs(d) > 100 else
        {
            return nil
        }
        let x = c.y * simd_length_squared(b) - b.y * simd_length_squared(c)
        let y = b.x * simd_length_squared(c) - c.x * simd_length_squared(b)
        let middle = SIMD2(x, y) / d
        return Fisheye.Circle(middle: middle + points[0], radius: simd_length(middle))
    }

    private static func agreeing(_ edge: [SIMD2<Float>], _ circle: Fisheye.Circle) -> [SIMD2<Float>]
    {
        edge.filter { abs(simd_distance($0, circle.middle) - circle.radius) < 1.5 }
    }
}
