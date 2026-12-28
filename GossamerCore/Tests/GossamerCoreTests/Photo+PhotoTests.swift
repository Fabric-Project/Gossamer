import CoreGraphics
import Foundation
import ImageIO
import Metal
import Testing
import simd

@testable import GossamerCore

/// Resizing on the CPU, written straight from the documented algorithms, to check the GPU against.
extension Photo
{
    /// Filters columns, then rows, without rounding in between.
    private func resized(_ w: Int, _ h: Int, support: Double, _ kernel: (Double) -> Double) -> Photo
    {
        func taps(_ input: Int, _ output: Int) -> [(first: Int, weights: [Float])]
        {
            let scale = Double(input) / Double(output)
            let stretch = max(scale, 1)
            let reach = support * stretch
            return (0..<output).map { i in
                let center = (Double(i) + 0.5) * scale
                let first = max(0, Int(center - reach + 0.5))
                let end = min(input, Int(center + reach + 0.5))
                let weights = (first..<end).map { kernel(abs((Double($0) + 0.5 - center) / stretch)) }
                let sum = weights.reduce(0, +)
                return (first, weights.map { Float($0 / sum) })
            }
        }
        let columns = taps(width, w)
        let rows = taps(height, h)
        var narrow = [Float](repeating: 0, count: w * height * 3)
        var output = [UInt8](repeating: 255, count: w * h * 4)
        rgba.withUnsafeBufferPointer { source in
            for y in 0..<height
            {
                for (x, tap) in columns.enumerated()
                {
                    for (k, weight) in tap.weights.enumerated()
                    {
                        for c in 0..<3
                        {
                            narrow[(y * w + x) * 3 + c] += weight * Float(source[(y * width + tap.first + k) * 4 + c])
                        }
                    }
                }
            }
        }
        for (y, tap) in rows.enumerated()
        {
            for x in 0..<w
            {
                for c in 0..<3
                {
                    var sum: Float = 0
                    for (k, weight) in tap.weights.enumerated()
                    {
                        sum += weight * narrow[((tap.first + k) * w + x) * 3 + c]
                    }
                    output[(y * w + x) * 4 + c] = UInt8(min(max(sum + 0.5, 0), 255))
                }
            }
        }
        return Photo(width: w, height: h, rgba: output)
    }

    func referenceBicubic(_ w: Int, _ h: Int) -> Photo
    {
        resized(w, h, support: 2) { x in x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0 }
    }

    func referenceTriangle(_ w: Int, _ h: Int) -> Photo
    {
        resized(w, h, support: 1) { max(0, 1 - $0) }
    }

    /// Largest and mean difference of any channel in steps of 1/255, and the share of values that differ by more than 2.
    func difference(_ other: Photo) -> (largest: Int, mean: Double, off: Double)
    {
        precondition(width == other.width && height == other.height)
        var largest = 0
        var sum = 0
        var off = 0
        for i in rgba.indices where i % 4 < 3
        {
            let d = abs(Int(rgba[i]) - Int(other.rgba[i]))
            largest = max(largest, d)
            sum += d
            off += d > 2 ? 1 : 0
        }
        let count = Double(width * height * 3)
        return (largest, Double(sum) / count, Double(off) / count)
    }

    /// What a lens with `distortion` would have made of this photo, which `camera` took without one. Zoomed in by `zoom` to stay inside it.
    func bent(_ distortion: Distortion, _ camera: Camera, zoom: Float) -> Photo
    {
        var output = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height
        {
            for x in 0..<width
            {
                let ray = distortion.undo((SIMD2(Float(x), Float(y)) + 0.5 - camera.center) / (camera.focal * zoom))
                let at = ray * camera.focal + camera.center - 0.5
                let x0 = Int(at.x.rounded(.down))
                let y0 = Int(at.y.rounded(.down))
                let f = at - SIMD2(Float(x0), Float(y0))
                func weights(_ f: Float) -> [Float]
                {
                    (-1...2).map {
                        let d = abs(Float($0) - f)
                        return d < 1 ? (1.5 * d - 2.5) * d * d + 1 : d < 2 ? (((d - 5) * d + 8) * d - 4) * -0.5 : 0
                    }
                }
                let wx = weights(f.x)
                let wy = weights(f.y)
                var sum = SIMD3<Float>.zero
                for j in 0..<4
                {
                    for i in 0..<4
                    {
                        let p = (min(max(y0 + j - 1, 0), height - 1) * width + min(max(x0 + i - 1, 0), width - 1)) * 4
                        sum += wx[i] * wy[j] * SIMD3(Float(rgba[p]), Float(rgba[p + 1]), Float(rgba[p + 2]))
                    }
                }
                for c in 0..<3
                {
                    output[(y * width + x) * 4 + c] = UInt8(min(max(sum[c] + 0.5, 0), 255))
                }
            }
        }
        return Photo(width: width, height: height, rgba: output)
    }
}
