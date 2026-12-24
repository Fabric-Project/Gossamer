import Foundation
import KataCore

/// Brute-force double-precision renderer: every splat at every pixel, no tiles, no cutoffs.
/// Written directly from the 3DGS image formation model, independent of the Metal code.
struct ReferenceRenderer {
    let camera: Camera
    let background: SIMD3<Double>

    private struct Flat {
        var depth, mx, my, a, b, c, opacity: Double
        var color: SIMD3<Double>
    }

    private func project(_ p: ArraySlice<Double>) -> Flat? {
        let p = Array(p)
        let w = [camera.rotation.0, camera.rotation.1, camera.rotation.2].map { [Double($0.x), Double($0.y), Double($0.z)] }
        let t = [Double(camera.translation.x), Double(camera.translation.y), Double(camera.translation.z)]
        let view = (0..<3).map { r in (0..<3).reduce(t[r]) { $0 + w[r][$1] * p[$1] } }
        guard view[2] > 0.01 else { return nil }
        let fx = Double(camera.focal.x), fy = Double(camera.focal.y)
        let j = [[fx / view[2], 0, -fx * view[0] / (view[2] * view[2])],
                 [0, fy / view[2], -fy * view[1] / (view[2] * view[2])]]
        let n = (p[6] * p[6] + p[7] * p[7] + p[8] * p[8] + p[9] * p[9]).squareRoot()
        let (qw, x, y, z) = (p[6] / n, p[7] / n, p[8] / n, p[9] / n)
        let r = [[1 - 2 * (y * y + z * z), 2 * (x * y - qw * z), 2 * (x * z + qw * y)],
                 [2 * (x * y + qw * z), 1 - 2 * (x * x + z * z), 2 * (y * z - qw * x)],
                 [2 * (x * z - qw * y), 2 * (y * z + qw * x), 1 - 2 * (x * x + y * y)]]
        func multiply(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
            a.map { row in b[0].indices.map { c in row.indices.reduce(0) { $0 + row[$1] * b[$1][c] } } }
        }
        let scale = (0..<3).map { r in (0..<3).map { r == $0 ? exp(p[3 + r]) : 0 } }
        let a = multiply(multiply(multiply(j, w), r), scale)
        let xx = zip(a[0], a[0]).reduce(0.1) { $0 + $1.0 * $1.1 }
        let yy = zip(a[1], a[1]).reduce(0.1) { $0 + $1.0 * $1.1 }
        let xy = zip(a[0], a[1]).reduce(0.0) { $0 + $1.0 * $1.1 }
        let det = xx * yy - xy * xy
        let color = SIMD3((0..<3).map { max(0, 0.5 + 0.28209479177387814 * p[11 + $0]) })
        return Flat(depth: view[2], mx: fx * view[0] / view[2] + Double(camera.center.x),
                    my: fy * view[1] / view[2] + Double(camera.center.y),
                    a: yy / det, b: -xy / det, c: xx / det, opacity: 1 / (1 + exp(-p[10])), color: color)
    }

    func render(_ parameters: [Double]) -> [SIMD3<Double>] {
        let flats = stride(from: 0, to: parameters.count, by: Splat.floatCount)
            .compactMap { project(parameters[$0..<$0 + Splat.floatCount]) }.sorted { $0.depth < $1.depth }
        return (0..<camera.width * camera.height).map { i in
            var color = SIMD3<Double>.zero, transmittance = 1.0
            for s in flats {
                let dx = Double(i % camera.width) + 0.5 - s.mx, dy = Double(i / camera.width) + 0.5 - s.my
                let alpha = s.opacity * exp(-0.5 * (s.a * dx * dx + 2 * s.b * dx * dy + s.c * dy * dy))
                color += s.color * alpha * transmittance
                transmittance *= 1 - alpha
            }
            return color + background * transmittance
        }
    }

    func loss(_ parameters: [Double], target: [SIMD3<Double>]) -> Double {
        zip(render(parameters), target).reduce(0) { sum, pair in
            let d = pair.0 - pair.1
            return sum + 0.5 * (d * d).sum()
        }
    }

    /// Central finite differences of `loss`.
    func numericalGradient(_ parameters: [Double], target: [SIMD3<Double>], step: Double = 1e-5) -> [Double] {
        var gradient = [Double](repeating: 0, count: parameters.count)
        gradient.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let out = buffer // Each iteration writes only its own element.
            DispatchQueue.concurrentPerform(iterations: parameters.count) { i in
                var up = parameters, down = parameters
                up[i] += step
                down[i] -= step
                out[i] = (loss(up, target: target) - loss(down, target: target)) / (2 * step)
            }
        }
        return gradient
    }
}

struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
