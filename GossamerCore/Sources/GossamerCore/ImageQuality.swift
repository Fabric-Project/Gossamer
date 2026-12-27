import Foundation

/// How close a render is to a photo, measured as InstantGS and 3DGS do.
public struct ImageQuality: Sendable {
    public var psnr, ssim: Double

    /// Leaves out what `reference` doesn't show.
    public init(_ image: Photo, _ reference: Photo) {
        precondition(image.width == reference.width && image.height == reference.height)
        let (w, h) = (image.width, image.height), shown = (0..<w * h).filter { reference.rgba[$0 * 4 + 3] != 0 }
        var squares = 0.0, total = 0.0
        for c in 0..<3 {
            let y = (0..<w * h).map { Float(reference.rgba[$0 * 4 + c]) / 255 }
            var x = y
            for i in shown { x[i] = Float(image.rgba[i * 4 + c]) / 255 }
            squares += zip(x, y).reduce(0.0) { $0 + Double(($1.0 - $1.1) * ($1.0 - $1.1)) }
            func blur(_ values: [Float]) -> [Float] { Self.blur(values, w, h) }
            let mx = blur(x), my = blur(y)
            let xx = blur(x.map { $0 * $0 }), yy = blur(y.map { $0 * $0 }), xy = blur(zip(x, y).map { $0 * $1 })
            for i in shown {
                let top = (2 * mx[i] * my[i] + 0.0001) * (2 * (xy[i] - mx[i] * my[i]) + 0.0009)
                let bottom = (mx[i] * mx[i] + my[i] * my[i] + 0.0001) * (xx[i] - mx[i] * mx[i] + yy[i] - my[i] * my[i] + 0.0009)
                total += Double(top / bottom)
            }
        }
        let count = Double(3 * max(shown.count, 1))
        psnr = -10 * log10(squares / count)
        ssim = total / count
    }

    /// 11x11 Gaussian with a standard deviation of 1.5, and zeros outside the image.
    private static func blur(_ values: [Float], _ w: Int, _ h: Int) -> [Float] {
        var taps = (-5...5).map { exp(-Float($0 * $0) / 4.5) }
        let sum = taps.reduce(0, +)
        for k in taps.indices { taps[k] /= sum }
        var rows = [Float](repeating: 0, count: w * h), output = rows
        for y in 0..<h {
            for x in 0..<w {
                var sum: Float = 0
                for k in max(-5, -x)...min(5, w - 1 - x) { sum += taps[k + 5] * values[y * w + x + k] }
                rows[y * w + x] = sum
            }
        }
        for y in 0..<h {
            for k in max(-5, -y)...min(5, h - 1 - y) {
                let tap = taps[k + 5]
                for x in 0..<w { output[y * w + x] += tap * rows[(y + k) * w + x] }
            }
        }
        return output
    }
}
