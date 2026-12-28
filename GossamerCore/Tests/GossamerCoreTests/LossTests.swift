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

    @Test func gradientMatchesFiniteDifferences() throws
    {
        let width = 13
        let height = 9
        var rng = SeededGenerator(state: 5)
        // The rendered image can exceed 1, and is not clamped.
        let image = (0..<width * height * 3).map { _ in Double.random(in: 0...1.2, using: &rng) }
        let target = Photo(
            width: width, height: height, rgba: (0..<width * height * 4).map { $0 % 4 == 3 ? 255 : .random(in: 0...255, using: &rng) })
        let y = (0..<width * height * 3).map { Double(target.rgba[$0 / 3 * 4 + $0 % 3]) / 255 }
        let weights = LossWeights(l1: 0.35, l2: 6, dssim: 0.65)

        let pixels = (0..<width * height).map { SIMD4(Float(image[$0 * 3]), Float(image[$0 * 3 + 1]), Float(image[$0 * 3 + 2]), 0) }
        let loss = try Loss(gpu: gpu)
        let output = try loss.encodeGradient(
            image: gpu.upload(pixels, as: "test image"), target: gpu.upload(target.rgba, as: "test target"),
            width: width, height: height, weights: weights)
        #expect(abs(Double(loss.takeTotal()) - Self.reference(image, y, width: width, height: height, weights: weights)) < 1e-4)
        #expect(loss.takeTotal() == 0, "each loss counts once")
        let actual = output.array(of: SIMD4<Float>.self, count: width * height)
        var worst = 0.0
        var largest = 0.0
        for k in image.indices
        {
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
}
