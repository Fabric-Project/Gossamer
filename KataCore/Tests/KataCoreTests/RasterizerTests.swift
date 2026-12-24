import Foundation
import Metal
import Testing
import KataCore

@Suite struct RasterizerTests {
    let rasterizer = try! Rasterizer(device: MTLCreateSystemDefaultDevice()!)

    // Neither side is a multiple of the 16x8 tile, and the camera is rotated and translated.
    static let camera: Camera = {
        let (c, s) = (Float(cos(0.2)), Float(sin(0.2)))
        return Camera(rotation: ([c, 0, s], [0, 1, 0], [-s, 0, c]), translation: [0.1, -0.05, 0.3],
                      focal: [45, 48], center: [21, 17], width: 43, height: 35)
    }()

    static func scene(count: Int = 24, seed: UInt64 = 7) -> [Splat] {
        var rng = SeededGenerator(state: seed)
        func r(_ range: ClosedRange<Float>) -> Float { .random(in: range, using: &rng) }
        return (0..<count).map { _ in
            Splat(position: [r(-1.2...1.2), r(-1...1), r(2...5)], logScale: [r(-3 ... -1), r(-3 ... -1), r(-3 ... -1)],
                  rotation: [r(0.2...1), r(-1...1), r(-1...1), r(-1...1)], opacityLogit: r(-2...2),
                  dc: [r(-1.5...1.5), r(-1.5...1.5), r(-1.5...1.5)])
        }
    }

    /// Cutoffs off, so the GPU computes the same function as the reference.
    static let exact: RenderSettings = {
        var settings = RenderSettings()
        settings.background = [0.2, 0.4, 0.6]
        settings.minAlpha = 1e-7
        settings.stopTransmittance = 0
        return settings
    }()

    static let reference = ReferenceRenderer(camera: camera, background: [0.2, 0.4, 0.6])

    static func doubles(_ splats: [Splat]) -> [Double] { splats.flatMap(\.floats).map(Double.init) }

    static func worstError(_ image: [SIMD4<Float>], _ expected: [SIMD3<Double>]) -> Double {
        guard image.count == expected.count else { return .infinity }
        return zip(image, expected).map { a, b in
            let d = SIMD3<Double>(Double(a.x), Double(a.y), Double(a.z)) - b
            return max(abs(d.x), abs(d.y), abs(d.z))
        }.max()!
    }

    @Test func imageMatchesReference() throws {
        let splats = Self.scene()
        let image = try rasterizer.render(splats, camera: Self.camera, settings: Self.exact)
        #expect(Self.worstError(image, Self.reference.render(Self.doubles(splats))) < 2e-5)
    }

    @Test func defaultCutoffsStayCloseToReference() throws {
        let splats = Self.scene(count: 200)
        var settings = RenderSettings()
        settings.background = Self.exact.background
        let image = try rasterizer.render(splats, camera: Self.camera, settings: settings)
        #expect(Self.worstError(image, Self.reference.render(Self.doubles(splats))) < 0.05)
    }

    @Test func splatsBehindTheCameraLeaveOnlyBackground() throws {
        var splat = Self.scene(count: 1)[0]
        splat.position = [0, 0, -4]
        let image = try rasterizer.render([splat], camera: Self.camera, settings: Self.exact)
        #expect(image.count == 43 * 35)
        #expect(image.allSatisfy { $0 == SIMD4(0.2, 0.4, 0.6, 1) })
    }

    @Test(arguments: Accumulation.allCases)
    func gradientsMatchFiniteDifferences(accumulation: Accumulation) throws {
        let splats = Self.scene()
        let target = Self.reference.render(Self.doubles(Self.scene(seed: 99)))
        let expected = Self.reference.numericalGradient(Self.doubles(splats), target: target)
        let actual = try rasterizer.gradients(splats, camera: Self.camera, settings: Self.exact,
                                              accumulation: accumulation) { image in
            zip(image, target).map { SIMD4($0.x - Float($1.x), $0.y - Float($1.y), $0.z - Float($1.z), 0) }
        }
        try #require(actual.count == expected.count)
        let groups = ["position": 0..<3, "logScale": 3..<6, "rotation": 6..<10, "opacity": 10..<11, "dc": 11..<14]
        for (name, range) in groups {
            let indices = expected.indices.filter { range.contains($0 % Splat.floatCount) }
            let largest = indices.map { abs(expected[$0]) }.max()!
            let worst = indices.map { abs(expected[$0] - Double(actual[$0])) }.max()!
            #expect(largest > 1e-3, "\(name) gradient is too small to test")
            #expect(worst / largest < 1e-3, "\(name): worst error \(worst), largest gradient \(largest)")
        }
    }

    @Test func accumulationMethodsAgreeWithDefaultCutoffs() throws {
        let splats = Self.scene(count: 2000)
        let results = try Accumulation.allCases.map {
            try rasterizer.gradients(splats, camera: Self.camera, settings: RenderSettings(), accumulation: $0) { $0 }
        }
        try #require(results[0].count == splats.count * Splat.floatCount && results[1].count == results[0].count)
        let largest = results[0].map(abs).max()!
        #expect(largest > 0)
        #expect(zip(results[0], results[1]).allSatisfy { abs($0 - $1) <= 1e-4 * largest })
    }
}
