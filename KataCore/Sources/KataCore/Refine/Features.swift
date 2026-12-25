import Accelerate
import Foundation
import simd

/// Points in a photo that can be found again in other photos, at sub-pixel precision (SIFT, Lowe 2004), with
/// square-rooted descriptors (Arandjelovic and Zisserman, 2012).
struct Features: Sendable {
    static let descriptorSize = 128

    /// In pixels of the photo, where pixel centers sit at +0.5.
    private(set) var positions: [SIMD2<Float>] = []
    private(set) var scales: [Float] = []
    private(set) var colors: [SIMD3<UInt8>] = []
    /// 128 bytes per feature, 512 times a unit vector.
    private(set) var descriptors: [UInt8] = []

    var count: Int { positions.count }

    private static let levels = 3, baseBlur: Float = 1.6, peak: Float = 0.02 / 3, edge: Float = 10

    private struct Keypoint {
        var octave: Int
        var x, y: Float
        /// Level of the blurred image to read, and the exact blur in pixels of the octave.
        var level: Int
        var blur: Float
        var angle: Float = 0
    }

    init(_ photo: Photo, limit: Int = 8192) {
        // Small photos are doubled first, which finds many more small features.
        let zoom = max(photo.width, photo.height) <= 1600 ? 2 : 1
        var image = Plane(gray: photo)
        var blur: Float = 0.5
        if zoom == 2 { image = image.doubled(); blur = 1 }
        image = image.blurred(by: (Self.baseBlur * Self.baseBlur - blur * blur).squareRoot())

        var pyramid: [[Plane]] = [], found: [Keypoint] = []
        while min(image.width, image.height) >= 16 {
            var octave = [image]
            for s in 1..<Self.levels + 3 {
                let before = Self.baseBlur * exp2(Float(s - 1) / Float(Self.levels)), after = Self.baseBlur * exp2(Float(s) / Float(Self.levels))
                octave.append(octave[s - 1].blurred(by: (after * after - before * before).squareRoot()))
            }
            found += Self.extrema(octave, index: pyramid.count)
            image = octave[Self.levels].halved()
            pyramid.append(octave)
        }

        // The largest features are the most reliable.
        found.sort { $0.blur * Float(1 << $0.octave) > $1.blur * Float(1 << $1.octave) }
        let oriented = found.prefix(limit).flatMap { Self.orientations($0, pyramid[$0.octave][$0.level]) }.prefix(limit)
        for k in oriented {
            let unit = Float(1 << k.octave), at = SIMD2(k.x * unit + 0.5, k.y * unit + 0.5) / Float(zoom)
            positions.append(at)
            scales.append(k.blur * unit / Float(zoom))
            colors.append(Self.color(photo, Int(at.x), Int(at.y)))
            descriptors += Self.descriptor(k, pyramid[k.octave][k.level])
        }
    }

    /// Mean of 3 x 3 pixels, which has less noise than one.
    private static func color(_ photo: Photo, _ x: Int, _ y: Int) -> SIMD3<UInt8> {
        var sum = SIMD3<Int>.zero, count = 0
        for v in max(y - 1, 0)...min(max(y, 0) + 1, photo.height - 1) { for u in max(x - 1, 0)...min(max(x, 0) + 1, photo.width - 1) {
            let i = (v * photo.width + u) * 4
            sum = sum &+ SIMD3(Int(photo.rgba[i]), Int(photo.rgba[i + 1]), Int(photo.rgba[i + 2]))
            count += 1
        } }
        return SIMD3(UInt8(sum.x / count), UInt8(sum.y / count), UInt8(sum.z / count))
    }

    /// Local extrema over position and blur of the difference between neighboring levels, refined below a pixel.
    private static func extrema(_ octave: [Plane], index: Int) -> [Keypoint] {
        let differences = (0..<levels + 2).map { octave[$0 + 1].minus(octave[$0]) }
        let w = octave[0].width, h = octave[0].height
        var result: [Keypoint] = []
        withPointers(differences) { d in
            for s in 1...levels {
                for y in 1..<h - 1 {
                    for x in 1..<w - 1 {
                        let i = y * w + x, v = d[s][i]
                        guard abs(v) > 0.5 * peak else { continue }
                        // Row neighbors first: they reject most pixels.
                        if v > 0 ? (v <= d[s][i - 1] || v <= d[s][i + 1]) : (v >= d[s][i - 1] || v >= d[s][i + 1]) { continue }
                        var isPeak = true
                        search: for l in s - 1...s + 1 {
                            for row in [i - w, i, i + w] {
                                for j in row - 1...row + 1 where !(l == s && j == i) {
                                    if v > 0 ? v <= d[l][j] : v >= d[l][j] { isPeak = false; break search }
                                }
                            }
                        }
                        if isPeak, let k = refine(d, x, y, s, w, h, index) { result.append(k) }
                    }
                }
            }
        }
        return result
    }

    /// Moves to the peak of a quadratic through the 26 neighbors. Drops weak peaks and points on straight edges.
    private static func refine(_ d: [UnsafePointer<Float>], _ x0: Int, _ y0: Int, _ s0: Int, _ w: Int, _ h: Int, _ octave: Int) -> Keypoint? {
        var (x, y, s) = (x0, y0, s0)
        for _ in 0..<5 {
            let i = y * w + x, v = d[s][i]
            let g = SIMD3((d[s][i + 1] - d[s][i - 1]) / 2, (d[s][i + w] - d[s][i - w]) / 2, (d[s + 1][i] - d[s - 1][i]) / 2)
            let xx = d[s][i + 1] + d[s][i - 1] - 2 * v, yy = d[s][i + w] + d[s][i - w] - 2 * v, ss = d[s + 1][i] + d[s - 1][i] - 2 * v
            let xy = (d[s][i + w + 1] - d[s][i + w - 1] - d[s][i - w + 1] + d[s][i - w - 1]) / 4
            let xs = (d[s + 1][i + 1] - d[s + 1][i - 1] - d[s - 1][i + 1] + d[s - 1][i - 1]) / 4
            let ys = (d[s + 1][i + w] - d[s + 1][i - w] - d[s - 1][i + w] + d[s - 1][i - w]) / 4
            let hessian = simd_float3x3(SIMD3(xx, xy, xs), SIMD3(xy, yy, ys), SIMD3(xs, ys, ss))
            guard abs(hessian.determinant) > 1e-20 else { return nil }
            let step = -(hessian.inverse * g)
            guard step.x.isFinite, step.y.isFinite, step.z.isFinite else { return nil }
            if simd_reduce_max(simd_abs(step)) < 0.6 {
                let trace = xx + yy, determinant = xx * yy - xy * xy
                guard abs(v + 0.5 * simd_dot(g, step)) >= peak, determinant > 0,
                      trace * trace * edge < (edge + 1) * (edge + 1) * determinant else { return nil }
                let exact = Float(s) + step.z
                return Keypoint(octave: octave, x: Float(x) + step.x, y: Float(y) + step.y, level: min(max(Int(exact.rounded()), 0), levels + 2),
                                blur: baseBlur * exp2(exact / Float(levels)))
            }
            guard simd_reduce_max(simd_abs(step)) < 1000 else { return nil }
            x += Int(step.x.rounded()); y += Int(step.y.rounded()); s += Int(step.z.rounded())
            guard x > 0, y > 0, x < w - 1, y < h - 1, s >= 1, s <= levels else { return nil }
        }
        return nil
    }

    /// One keypoint for each of at most two strong gradient directions around it.
    private static func orientations(_ k: Keypoint, _ image: Plane) -> [Keypoint] {
        var histogram = [Float](repeating: 0, count: 36)
        let spread = 1.5 * k.blur, radius = Int((3 * spread).rounded())
        image.gradients(around: k.x, k.y, radius) { dx, dy, gx, gy in
            let bin = Int((atan2(gy, gx) / (2 * .pi) * 36).rounded())
            histogram[(bin + 36) % 36] += (gx * gx + gy * gy).squareRoot() * exp(-(dx * dx + dy * dy) / (2 * spread * spread))
        }
        for _ in 0..<2 {
            let old = histogram
            for i in 0..<36 { histogram[i] = (old[(i + 35) % 36] + old[i] + old[(i + 1) % 36]) / 3 }
        }
        let highest = histogram.max()!
        guard highest > 0 else { return [] }
        let peaks = (0..<36).filter {
            histogram[$0] >= 0.8 * highest && histogram[$0] > histogram[($0 + 35) % 36] && histogram[$0] >= histogram[($0 + 1) % 36]
        }.sorted { histogram[$0] > histogram[$1] }
        return peaks.prefix(2).map { i in
            let left = histogram[(i + 35) % 36], right = histogram[(i + 1) % 36]
            var copy = k
            let offset = 0.5 * (left - right) / (left - 2 * histogram[i] + right)
            copy.angle = (Float(i) + offset) * (.pi / 18)
            return copy
        }
    }

    /// 4x4 cells of 8 gradient directions, relative to the keypoint's own direction and size.
    private static func descriptor(_ k: Keypoint, _ image: Plane) -> [UInt8] {
        // A border around the cells and wrapped directions keeps the interpolation free of special cases.
        var bins = [Float](repeating: 0, count: 6 * 6 * 8)
        let cell = 3 * k.blur, c = cos(k.angle) / cell, s = sin(k.angle) / cell
        let radius = min(Int((cell * 2.5 * Float(2).squareRoot()).rounded(.up)), max(image.width, image.height))
        bins.withUnsafeMutableBufferPointer { bins in
            image.gradients(around: k.x, k.y, radius) { dx, dy, gx, gy in
                let u = c * dx + s * dy, v = -s * dx + c * dy, a = u + 2.5, b = v + 2.5
                guard a >= 0, b >= 0, a < 5, b < 5 else { return } // After adding, which may round up to 5
                let weight = (gx * gx + gy * gy).squareRoot() * exp(-(u * u + v * v) / 8)
                var turn = (atan2(gy, gx) - k.angle) / (2 * .pi)
                turn -= turn.rounded(.down)
                let o = turn * 8, (i, j, m) = (Int(a), Int(b), Int(o))
                let (fa, fb, fo) = (a - Float(i), b - Float(j), o - Float(m))
                for (jj, wb) in [(j, 1 - fb), (j + 1, fb)] {
                    for (ii, wa) in [(i, 1 - fa), (i + 1, fa)] {
                        let at = (jj * 6 + ii) * 8, amount = weight * wa * wb
                        bins[at + m % 8] += amount * (1 - fo)
                        bins[at + (m + 1) % 8] += amount * fo
                    }
                }
            }
        }
        var result: [Float] = []
        for j in 1...4 { for i in 1...4 { result += bins[(j * 6 + i) * 8..<(j * 6 + i) * 8 + 8] } }
        // Limiting single directions makes lighting changes matter less.
        let limit = 0.2 * result.reduce(0) { $0 + $1 * $1 }.squareRoot()
        result = result.map { min($0, limit) }
        let sum = max(result.reduce(0, +), 1e-12)
        return result.map { UInt8(min(512 * ($0 / sum).squareRoot(), 255)) }
    }
}

private func withPointers<T>(_ planes: [Plane], _ body: ([UnsafePointer<Float>]) -> T) -> T {
    func next(_ i: Int, _ pointers: [UnsafePointer<Float>]) -> T {
        i == planes.count ? body(pointers) : planes[i].values.withUnsafeBufferPointer { next(i + 1, pointers + [$0.baseAddress!]) }
    }
    return next(0, [])
}

/// A one-channel image.
private struct Plane {
    var width, height: Int
    var values: [Float]

    init(width: Int, height: Int) { (self.width, self.height, values) = (width, height, [Float](repeating: 0, count: width * height)) }

    init(gray photo: Photo) {
        self.init(width: photo.width, height: photo.height)
        photo.rgba.withUnsafeBufferPointer { p in
            for i in values.indices { values[i] = (0.299 * Float(p[i * 4]) + 0.587 * Float(p[i * 4 + 1]) + 0.114 * Float(p[i * 4 + 2])) / 255 }
        }
    }

    /// Twice the size: output pixel u covers the source at (u + 0.5) / 2.
    func doubled() -> Plane {
        var output = Plane(width: width * 2, height: height * 2)
        for y in 0..<output.height {
            let near = y / 2, far = min(max(y % 2 == 0 ? near - 1 : near + 1, 0), height - 1)
            for x in 0..<output.width {
                let a = x / 2, b = min(max(x % 2 == 0 ? a - 1 : a + 1, 0), width - 1)
                output.values[y * output.width + x] = 0.75 * (0.75 * values[near * width + a] + 0.25 * values[near * width + b])
                    + 0.25 * (0.75 * values[far * width + a] + 0.25 * values[far * width + b])
            }
        }
        return output
    }

    func halved() -> Plane {
        var output = Plane(width: width / 2, height: height / 2)
        for y in 0..<output.height { for x in 0..<output.width { output.values[y * output.width + x] = values[2 * y * width + 2 * x] } }
        return output
    }

    func minus(_ other: Plane) -> Plane {
        var output = Plane(width: width, height: height)
        vDSP_vsub(other.values, 1, values, 1, &output.values, 1, vDSP_Length(values.count))
        return output
    }

    func blurred(by sigma: Float) -> Plane {
        let radius = Int((4 * sigma).rounded(.up))
        var kernel = (-radius...radius).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }
        let sum = kernel.reduce(0, +)
        kernel = kernel.map { $0 / sum }
        var output = Plane(width: width, height: height)
        values.withUnsafeBufferPointer { source in
            output.values.withUnsafeMutableBufferPointer { target in
                var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: source.baseAddress!), height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width * 4)
                var to = vImage_Buffer(data: target.baseAddress!, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width * 4)
                let count = UInt32(kernel.count)
                let error = vImageSepConvolve_PlanarF(&from, &to, nil, 0, 0, kernel, count, kernel, count, 0, 0, vImage_Flags(kvImageEdgeExtend))
                precondition(error == kvImageNoError, "blur failed: \(error)")
            }
        }
        return output
    }

    /// Calls `body` with the offset from the center and the gradient, for every pixel in a square.
    @inline(__always)
    func gradients(around cx: Float, _ cy: Float, _ radius: Int, _ body: (Float, Float, Float, Float) -> Void) {
        let x0 = Int(cx.rounded()), y0 = Int(cy.rounded())
        let xs = max(x0 - radius, 1)..<max(min(x0 + radius + 1, width - 1), max(x0 - radius, 1))
        let ys = max(y0 - radius, 1)..<max(min(y0 + radius + 1, height - 1), max(y0 - radius, 1))
        values.withUnsafeBufferPointer { v in
            for y in ys {
                for x in xs {
                    let i = y * width + x
                    body(Float(x) - cx, Float(y) - cy, v[i + 1] - v[i - 1], v[i + width] - v[i - width])
                }
            }
        }
    }
}
