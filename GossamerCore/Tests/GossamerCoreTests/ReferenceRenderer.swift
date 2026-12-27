import Foundation
import GossamerCore

/// Brute-force double-precision renderer: every splat at every pixel, no tiles, no cutoffs.
/// Written directly from the 3DGS image formation model, independent of the Metal code.
///
/// The pixel filter widens every splat, and InstantGS dims it by sqrt(det before / det after) to compensate. Training
/// holds that factor constant, and treats the dimmed opacity as if it changed one for one with the original. `Frozen`
/// carries both values from the unperturbed splat, so that finite differences measure the same thing.
struct ReferenceRenderer {
    let camera: Camera
    let background: SIMD3<Double>
    /// See `RenderSettings.nearness`
    var nearness = 0.0

    /// 14 geometry floats, then 15 coefficients of RGB.
    static let width = Splat.floatCount + 45

    struct Frozen { var opacity, factor: Double }

    static func basis(_ d: [Double]) -> [Double] {
        let (x, y, z) = (d[0], d[1], d[2])
        let c1 = (3 / (4 * Double.pi)).squareRoot(), c2 = (15 / (4 * Double.pi)).squareRoot()
        let c20 = (5 / (16 * Double.pi)).squareRoot(), c33 = (35 / (32 * Double.pi)).squareRoot()
        let c32 = (105 / (4 * Double.pi)).squareRoot(), c31 = (21 / (32 * Double.pi)).squareRoot(), c30 = (7 / (16 * Double.pi)).squareRoot()
        return [-c1 * y, c1 * z, -c1 * x,
                c2 * x * y, -c2 * y * z, c20 * (3 * z * z - 1), -c2 * x * z, c2 / 2 * (x * x - y * y),
                -c33 * y * (3 * x * x - y * y), c32 * x * y * z, -c31 * y * (5 * z * z - 1), c30 * z * (5 * z * z - 3),
                -c31 * x * (5 * z * z - 1), c32 / 2 * z * (x * x - y * y), -c33 * x * (x * x - 3 * y * y)]
    }

    private struct Flat {
        var depth, mx, my, a, b, c, opacity: Double
        var color: SIMD3<Double>
        var frozen: Frozen
    }

    private func project(_ p: ArraySlice<Double>, frozen: Frozen?) -> Flat? {
        let p = Array(p)
        let w = [camera.rotation.0, camera.rotation.1, camera.rotation.2].map { [Double($0.x), Double($0.y), Double($0.z)] }
        let t = [Double(camera.translation.x), Double(camera.translation.y), Double(camera.translation.z)]
        let view = (0..<3).map { r in (0..<3).reduce(t[r]) { $0 + w[r][$1] * p[$1] } }
        guard view[2] > 0.2 else { return nil }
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
        let origin: [Double] = (0..<3).map { c in -(w[0][c] * t[0] + w[1][c] * t[1] + w[2][c] * t[2]) }
        let offset = (0..<3).map { p[$0] - origin[$0] }
        let distance = offset.map { $0 * $0 }.reduce(0, +).squareRoot()
        let basis = Self.basis(offset.map { $0 / distance })
        var color = SIMD3<Double>.zero
        for c in 0..<3 {
            var sum = 0.5 + 0.28209479177387814 * p[11 + c]
            for k in 0..<15 { sum += basis[k] * p[14 + k * 3 + c] }
            color[c] = max(0, sum)
        }
        if nearness > 0 { color = [nearness / view[2], 0, 0] }
        let alpha = 1 / (1 + exp(-p[10]))
        let unfiltered: Double = max(1e-6, (xx - 0.1) * (yy - 0.1) - xy * xy)
        let now = Frozen(opacity: alpha, factor: (unfiltered / det).squareRoot())
        let fixed = frozen ?? now
        return Flat(depth: view[2], mx: fx * view[0] / view[2] + Double(camera.center.x),
                    my: fy * view[1] / view[2] + Double(camera.center.y),
                    a: yy / det, b: -xy / det, c: xx / det,
                    opacity: fixed.opacity * fixed.factor + alpha - fixed.opacity, color: color, frozen: now)
    }

    func freeze(_ parameters: [Double]) -> [Frozen] {
        stride(from: 0, to: parameters.count, by: Self.width).map {
            project(parameters[$0..<$0 + Self.width], frozen: nil)?.frozen ?? Frozen(opacity: 0, factor: 1)
        }
    }

    func render(_ parameters: [Double], frozen: [Frozen]? = nil) -> [SIMD3<Double>] {
        let flats = (0..<parameters.count / Self.width).compactMap { i in
            project(parameters[i * Self.width..<(i + 1) * Self.width], frozen: frozen?[i])
        }.sorted { $0.depth < $1.depth }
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

    func loss(_ parameters: [Double], frozen: [Frozen], target: [SIMD3<Double>]) -> Double {
        zip(render(parameters, frozen: frozen), target).reduce(0) { sum, pair in
            let d = pair.0 - pair.1
            return sum + 0.5 * (d * d).sum()
        }
    }

    /// Central finite differences of `loss`.
    func numericalGradient(_ parameters: [Double], target: [SIMD3<Double>], step: Double = 1e-5) -> [Double] {
        let frozen = freeze(parameters)
        var gradient = [Double](repeating: 0, count: parameters.count)
        gradient.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let out = buffer // Each iteration writes only its own element.
            DispatchQueue.concurrentPerform(iterations: parameters.count) { i in
                var up = parameters, down = parameters
                up[i] += step
                down[i] -= step
                out[i] = (loss(up, frozen: frozen, target: target) - loss(down, frozen: frozen, target: target)) / (2 * step)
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

/// Leaves out the 5 motion values at the end of each splat's gradient.
func withoutMotion(_ gradients: [Float]) -> [Float] {
    gradients.enumerated().filter { $0.offset % 64 < 59 }.map(\.element)
}
