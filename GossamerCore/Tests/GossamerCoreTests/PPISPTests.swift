import Foundation
import Metal
import Testing
import simd
@testable import GossamerCore

/// PPISP on the CPU, written straight from its authors' code, to check ours against.
private func reference(_ rgb: [Double], at uv: SIMD2<Double>, photo: [Double], lens: [Double]) -> [Double] {
    var x = rgb.map { max($0, 0) * exp2(photo[0]) }
    for c in 0..<3 {
        let v = lens[(c * 5)..<(c * 5 + 5)].map { $0 }, r = simd_length_squared(uv - SIMD2(v[0], v[1]))
        x[c] *= min(max(1 + v[2] * r + v[3] * r * r + v[4] * r * r * r, 0), 1)
    }
    let o = PPISP.offsets(Array(photo[1...]))
    typealias V = SIMD3<Double>
    let blue = V(o[0], o[1], 1), red = V(1 + o[2], o[3], 1), green = V(o[4], 1 + o[5], 1), n = V(1.0 / 3 + o[6], 1.0 / 3 + o[7], 1)
    let t = simd_double3x3(columns: (blue, red, green))
    let skew = simd_double3x3(rows: [V(0, -n.z, n.y), V(n.z, 0, -n.x), V(-n.y, n.x, 0)]), m = (skew * t).transpose
    let weights = simd_cross(m.columns.0, m.columns.1)
    let inverse = simd_double3x3(rows: [V(-1, -1, 1), V(1, 0, 0), V(0, 1, 0)])
    var h = t * simd_double3x3(diagonal: weights) * inverse
    h = h * (1 / h.columns.2.z)
    let light = x[0] + x[1] + x[2], moved = h * SIMD3(x[0], x[1], light), scaled = moved * (light / (moved.z + 1e-5))
    x = [scaled.x, scaled.y, scaled.z - scaled.x - scaled.y].map { min(max($0, 0), 1) }
    return (0..<3).map { c in
        let k = PPISP.curve(lens, c), (toe, shoulder, gamma, center) = (k[0], k[1], k[2], k[3]), a = shoulder * center / ((shoulder - toe) * center + toe)
        let y = x[c] <= center ? a * pow(x[c] / center, toe) : 1 - (1 - a) * pow((1 - x[c]) / (1 - center), shoulder)
        return pow(max(y, 0), gamma)
    }
}

@Suite struct PPISPTests {
    let gpu = try! GPU(device: MTLCreateSystemDefaultDevice()!)
    let width = 24, height = 15

    private func example() -> (photo: [Double], lens: [Double], image: [SIMD4<Float>], weights: [SIMD4<Float>]) {
        var random = SeededRandom(state: 5)
        let photo = [-0.4] + (0..<8).map { _ in Double.random(in: -1...1, using: &random) }
        var lens = PPISP.plainLens.map { $0 + Double.random(in: -0.4...0.4, using: &random) }
        for c in 0..<3 { (lens[c * 5], lens[c * 5 + 1], lens[c * 5 + 2], lens[c * 5 + 3], lens[c * 5 + 4]) = (0.03, -0.05, -0.6 - 0.1 * Double(c), -0.4, 0.2) }
        let image = (0..<width * height).map { _ in SIMD4<Float>(.random(in: 0.05...0.85, using: &random), .random(in: 0.05...0.85, using: &random), .random(in: 0.05...0.85, using: &random), 0) }
        let weights = image.map { _ in SIMD4<Float>(.random(in: -1...1, using: &random), .random(in: -1...1, using: &random), .random(in: -1...1, using: &random), 0) }
        return (photo, lens, image, weights)
    }

    private func place(_ i: Int) -> SIMD2<Double> { (SIMD2(Double(i % width), Double(i / width)) + 0.5 - SIMD2(Double(width), Double(height)) / 2) / Double(max(width, height)) }

    @Test func matchesTheAuthorsMath() throws {
        let e = example(), isp = try PPISP(gpu: gpu, lenses: [0])
        let output = try isp.encodeDevelop(gpu.upload(e.image, as: "in"), .init(photo: e.photo[...], lens: e.lens[...]), width: width, height: height).array(of: SIMD4<Float>.self, count: width * height)
        for i in output.indices {
            let expected = reference((0..<3).map { Double(e.image[i][$0]) }, at: place(i), photo: e.photo, lens: e.lens)
            for c in 0..<3 { #expect(abs(Double(output[i][c]) - expected[c]) < 2e-5) }
        }
        let plain = try isp.encodeDevelop(gpu.upload(e.image, as: "in"), isp.settings(photo: 0, lens: 0), width: width, height: height).array(of: SIMD4<Float>.self, count: width * height)
        #expect(zip(plain, e.image).allSatisfy { simd_reduce_max(simd_abs($0 - $1)) < 1e-4 }, "changes nothing at first")
    }

    /// The parts of a fisheye photo are darkened by where they were in the whole.
    @Test func darkensPartsLikeTheWhole() throws {
        let e = example(), isp = try PPISP(gpu: gpu, lenses: [0]), camera = Camera(focal: [20, 20], center: [Float(width) / 3, Float(height) / 2], width: width, height: height)
        var lens = Fisheye(width: 800, height: 600)
        lens.distortion.k1 = -0.04
        for side in [Panorama.Side.front, .left] {
            let output = try isp.encodeDevelop(gpu.upload(e.image, as: "in"), .init(photo: e.photo[...], lens: e.lens[...]), width: width, height: height, part: .init(camera, side, of: lens))
                .array(of: SIMD4<Float>.self, count: width * height)
            for i in output.indices {
                let p = SIMD2(Float(i % width), Float(i / width)) + 0.5, d = side.turn.transpose * SIMD3((p - camera.center) / camera.focal, 1), at = (lens.project(d) - [400, 300]) / 800
                guard simd_reduce_max(simd_abs(at)) < 0.5 else { continue }
                let expected = reference((0..<3).map { Double(e.image[i][$0]) }, at: SIMD2<Double>(at), photo: e.photo, lens: e.lens)
                for c in 0..<3 { #expect(abs(Double(output[i][c]) - expected[c]) < 1e-4) }
            }
        }
    }

    @Test func gradientsMatchDifferences() throws {
        let e = example(), isp = try PPISP(gpu: gpu, lenses: [0], start: e.photo + e.lens)
        _ = try isp.encodeGradient(gpu.upload(e.image, as: "in"), gpu.upload(e.weights, as: "weights"), photo: 0, lens: 0, width: width, height: height)
        let byImage = try gpu.buffer("developGradient", length: 16).array(of: SIMD4<Float>.self, count: width * height), found = isp.parameterGradient()
        func loss(_ p: [Double]) -> Double {
            e.image.indices.reduce(0) { sum, i in
                let out = reference((0..<3).map { Double(e.image[i][$0]) }, at: place(i), photo: Array(p[..<9]), lens: Array(p[9...]))
                return sum + (0..<3).reduce(0) { $0 + out[$1] * Double(e.weights[i][$1]) }
            }
        }
        for k in 0..<36 {
            var (more, less) = (e.photo + e.lens, e.photo + e.lens)
            more[k] += 1e-5
            less[k] -= 1e-5
            let expected = (loss(more) - loss(less)) / 2e-5
            #expect(abs(found[k] - expected) < 0.01 * abs(expected) + 2e-3, "parameter \(k): \(found[k]), \(expected)")
        }
        for i in stride(from: 0, to: width * height, by: 7) { for c in 0..<3 {
            func value(_ d: Double) -> Double {
                var rgb = (0..<3).map { Double(e.image[i][$0]) }
                rgb[c] += d
                let out = reference(rgb, at: place(i), photo: e.photo, lens: e.lens)
                return (0..<3).reduce(0) { $0 + out[$1] * Double(e.weights[i][$1]) }
            }
            let expected = (value(1e-6) - value(-1e-6)) / 2e-6
            #expect(abs(Double(byImage[i][c]) - expected) < 0.01 * abs(expected) + 2e-3, "pixel \(i) \(c): \(byImage[i][c]), \(expected)")
        } }
    }

    /// Files can't hold a tone curve, so it goes into the colors. Seen from any side, they must come out as `develop` would make them.
    @Test func exportedColorsMatch() throws {
        let e = example()
        let settings = PPISP.Settings(photo: e.photo[...], lens: e.lens[...], vignettes: false), unit: Float = 0.28209479
        let color = SIMD3<Float>(0.4, 0.55, 0.3), turn = SIMD3<Float>(0.03, -0.02, 0.01)
        var mean = (0..<3).map { (color[$0] - 0.5) / unit }, harmonics = [Float](repeating: 0, count: 45)
        for c in 0..<3 { harmonics[c * 15 + 4] = turn[c] }
        settings.apply(to: &mean, harmonics: &harmonics)
        for side in [Float(-1), 0, 1] {
            let wanted = settings.develop(color + side * turn)
            for c in 0..<3 { #expect(abs(0.5 + unit * mean[c] + side * harmonics[c * 15 + 4] - wanted[c]) < 0.004) }
        }
    }

    /// A photo with less light must be developed darker by as much, and gray must take on its tint.
    @Test func startsFromMeasuredDifferences() throws {
        let gain = SIMD3<Float>(1.6, 1.3, 1.1), settings = PPISP.Settings(photo: PPISP.photo(matching: gain)[...], lens: PPISP.plainLens[...])
        let made = settings.develop(SIMD3(repeating: 0.5))
        for c in 0..<3 { #expect(abs(made[c] - 0.5 * pow(gain[c], -1 / 2.2)) < 0.002, "\(made)") }
        #expect(PPISP.photo(matching: .one).allSatisfy { abs($0) < 1e-6 })
    }

    /// Photos of a flat wall that differ only by what the camera did. That must be found again, for the most part.
    @Test func findsVignettingAndExposure() throws {
        let (w, h) = (48, 32), isp = try PPISP(gpu: gpu, lenses: [0, 0, 0, 0]), stops = [-0.3, 0.1, 0.4, -0.2]
        var lens = PPISP.plainLens
        for c in 0..<3 { lens[c * 5 + 2] = -1 }
        let wall = [SIMD4<Float>](repeating: [0.5, 0.45, 0.4, 0], count: w * h), truths = try stops.map { stop in
            try isp.encodeDevelop(gpu.upload(wall, as: "wall"), .init(photo: ([stop] + [Double](repeating: 0, count: 8))[...], lens: lens[...]), width: w, height: h).array(of: SIMD4<Float>.self, count: w * h)
        }
        for _ in 0..<300 {
            for photo in 0..<4 {
                let seen = try isp.encodeDevelop(gpu.upload(wall, as: "wall"), isp.settings(photo: photo, lens: 0), width: w, height: h).array(of: SIMD4<Float>.self, count: w * h)
                _ = try isp.encodeGradient(gpu.upload(wall, as: "wall"), gpu.upload(zip(seen, truths[photo]).map { ($0 - $1) * 2 / Float(3 * w * h) }, as: "difference"), photo: photo, lens: 0, width: w, height: h)
            }
            isp.update(rate: 0.02)
        }
        for photo in 0..<4 {
            let seen = try isp.encodeDevelop(gpu.upload(wall, as: "wall"), isp.settings(photo: photo, lens: 0), width: w, height: h).array(of: SIMD4<Float>.self, count: w * h)
            #expect(zip(seen, truths[photo]).allSatisfy { simd_reduce_max(simd_abs($0 - $1)) < 0.02 }, "photo \(photo)")
        }
    }
}

@Suite struct PPISPControllerTests {
    /// Scenes that a camera made brighter the darker they are. The controller must learn to do the same for one it has not seen.
    @Test func learnsAutomaticExposure() throws {
        var random = SeededRandom(state: 3)
        let count = PPISPController.side * PPISPController.side, curve: [Float] = [1, 1, 1, 0.5, 1, 1, 1, 0.5, 1, 1, 1, 0.5]
        func scene(_ level: Float) -> (image: [Float], stops: Float) { ((0..<count * 3).map { _ in level * .random(in: 0.8...1.2, using: &random) }, log2(0.4 / level) / 2) }
        let examples = (0..<40).map { i -> PPISPController.Example in
            let s = scene(0.2 + 0.4 * Float(i) / 39)
            return .init(image: s.image, photo: s.image.map { min($0 * exp2(s.stops), 1) }, exposure: 0)
        }
        let controller = try PPISPController(device: MTLCreateSystemDefaultDevice()!, examples: examples, falloff: [Float](repeating: 1, count: count * 3), curve: curve, steps: 200, seed: 0)
        for level in [Float(0.25), 0.35, 0.5] {
            let s = scene(level), found = try controller.predict(s.image, exposure: 0)
            #expect(abs(Float(found[0]) - s.stops) < 0.08, "\(level): \(found[0]), \(s.stops)")
        }
    }
}
