import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite struct LossTests
{
    let gpu = try! GPU(device: MTLCreateSystemDefaultDevice()!)

    /// The loss of InstantGS, written out plainly: per-channel mean of L1, L2 and 1 - SSIM over 3x3 windows.
    static func reference(_ x: [Double], _ y: [Double], width: Int, height: Int, weights: LossWeights) -> Double
    {
        let tap = [0.307801329123, 0.384397341753, 0.307801329123]
        var sum = 0.0
        for c in 0..<3
        {
            for row in 0..<height
            {
                for column in 0..<width
                {
                    var mx = 0.0
                    var my = 0.0
                    var xx = 0.0
                    var yy = 0.0
                    var xy = 0.0
                    for j in -1...1 where row + j >= 0 && row + j < height
                    {
                        for i in -1...1 where column + i >= 0 && column + i < width
                        {
                            let k = ((row + j) * width + column + i) * 3 + c
                            let w = tap[j + 1] * tap[i + 1]
                            mx += w * x[k]
                            my += w * y[k]
                            xx += w * x[k] * x[k]
                            yy += w * y[k] * y[k]
                            xy += w * x[k] * y[k]
                        }
                    }
                    let top = (2 * mx * my + 0.0001) * (2 * (xy - mx * my) + 0.0009)
                    let bottom = (mx * mx + my * my + 0.0001) * (xx - mx * mx + yy - my * my + 0.0009)
                    let d = x[(row * width + column) * 3 + c] - y[(row * width + column) * 3 + c]
                    sum += Double(weights.l1) * abs(d) + Double(weights.l2) * d * d + Double(weights.dssim) * (1 - top / bottom)
                }
            }
        }
        return sum / Double(3 * width * height)
    }

    /// The larger size needs several blocks each way. In the last case some of the photo shows nothing, where the image counts as right.
    @Test(arguments: [(width: 13, height: 9, hidden: 0..<0), (width: 37, height: 18, hidden: 0..<0), (width: 37, height: 18, hidden: 300..<340)])
    func gradientMatchesFiniteDifferences(width: Int, height: Int, hidden: Range<Int>) throws
    {
        var rng = SeededGenerator(state: 5)
        // The rendered image can exceed 1, and is not clamped.
        let rendered = (0..<width * height * 3).map { _ in Double.random(in: 0...1.2, using: &rng) }
        let target = Photo(
            width: width, height: height,
            rgba: (0..<width * height * 4).map { $0 % 4 == 3 ? (hidden.contains($0 / 4) ? 0 : 255) : .random(in: 0...255, using: &rng) })
        let y = (0..<width * height * 3).map { Double(target.rgba[$0 / 3 * 4 + $0 % 3]) / 255 }
        let image = rendered.indices.map { hidden.contains($0 / 3) ? y[$0] : rendered[$0] }
        let weights = LossWeights(l1: 0.35, l2: 6, dssim: 0.65)

        let pixels = (0..<width * height).map {
            SIMD4(Float(rendered[$0 * 3]), Float(rendered[$0 * 3 + 1]), Float(rendered[$0 * 3 + 2]), 0)
        }
        let loss = try Loss(gpu: gpu)
        let output = try loss.encodeGradient(
            image: gpu.upload(pixels, as: "test image"), target: gpu.upload(target.rgba, as: "test target"),
            width: width, height: height, weights: weights)
        let total = Double(loss.takeTotal())
        #expect(!hidden.isEmpty || abs(total - Self.reference(image, y, width: width, height: height, weights: weights)) < 1e-4)
        #expect(loss.takeTotal() == 0, "each loss counts once")
        let actual = output.array(of: SIMD4<Float>.self, count: width * height)
        var worst = 0.0
        var largest = 0.0
        for k in image.indices
        {
            guard !hidden.contains(k / 3) else
            {
                #expect(actual[k / 3] == .zero)
                continue
            }
            var up = image
            var down = image
            up[k] += 1e-6
            down[k] -= 1e-6
            let expected =
                (Self.reference(up, y, width: width, height: height, weights: weights)
                    - Self.reference(down, y, width: width, height: height, weights: weights)) / 2e-6
            worst = max(worst, abs(expected - Double(actual[k / 3][k % 3])))
            largest = max(largest, abs(expected))
        }
        #expect(worst / largest < 1e-3, "worst error \(worst), largest gradient \(largest)")
    }

    /// Empty pixels are right in the room and wrong on people, and unknown ones don't count.
    @Test func depthGradientPullsTowardTheRightNearness() throws
    {
        // Nearness and what shows through, for a room pixel that is right, too near, empty, half empty, then an empty one of people and an unknown one
        let image: [SIMD4<Float>] = [[2, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0.5], [0, 0, 0, 1], [5, 0, 0, 0]]
        let target: [SIMD2<Float16>] = [[2, 1], [2, 1], [2, 1], [2, 1], [2, 2], [2, 0]]
        let buffer = try gpu.upload(image, as: "test nearness")
        let output = try Loss(gpu: gpu).encodeDepthGradient(
            image: buffer, target: gpu.upload(target, as: "test nearness target"), pixels: 6, weight: 6)
        let g = output.array(of: SIMD4<Float>.self, count: 6).map(\.x)
        #expect(g[0] == 0 && abs(g[1] - 0.5) < 1e-3 && g[2] == 0 && g[3] == 0 && abs(g[4] + 0.5) < 1e-3 && g[5] == 0, "\(g)")
        #expect(buffer.array(of: SIMD4<Float>.self, count: 6).map(\.x) == [2, 3, 2, 2, 0, 5]) // What the backward pass goes by
    }
}
