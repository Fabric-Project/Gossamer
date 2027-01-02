import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct RasterizerTests
{
    let rasterizer = try! Rasterizer(device: MTLCreateSystemDefaultDevice()!)

    // Neither side is a multiple of the 16x8 tile, and the camera is rotated and translated.
    static let camera: Camera = {
        let c = Float(cos(0.2))
        let s = Float(sin(0.2))
        return Camera(
            rotation: ([c, 0, s], [0, 1, 0], [-s, 0, c]), translation: [0.1, -0.05, 0.3],
            focal: [45, 48], center: [21, 17], width: 43, height: 35)
    }()

    static func scene(count: Int = 24, seed: UInt64 = 7) -> [Splat]
    {
        var rng = SeededGenerator(state: seed)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &rng)
        }
        return (0..<count).map { _ in
            Splat(
                position: [r(-1.2...1.2), r(-1...1), r(2...5)], logScale: [r(-3 ... -1), r(-3 ... -1), r(-3 ... -1)],
                rotation: [r(0.2...1), r(-1...1), r(-1...1), r(-1...1)], opacityLogit: r(-2...2),
                dc: [r(-1.5...1.5), r(-1.5...1.5), r(-1.5...1.5)])
        }
    }

    /// Colors that vary with direction, up to degree 3.
    static func rest(count: Int, seed: UInt64 = 21) -> [Float]
    {
        var rng = SeededGenerator(state: seed)
        return (0..<count * 45).map { _ in .random(in: -0.3...0.3, using: &rng) }
    }

    /// The same as splats keep them, in 16 bits
    static func keptRest(count: Int, seed: UInt64 = 21) -> [Float]
    {
        rest(count: count, seed: seed).map { Float(Float16($0)) }
    }

    /// Cutoffs off, so the GPU computes the same function as the reference.
    static let exact: RenderSettings = {
        var settings = RenderSettings()
        settings.background = [0.2, 0.4, 0.6]
        settings.minAlpha = 1e-7
        settings.stopTransmittance = 0
        return settings
    }()

    /// The most that 16-bit colors and opacities may change a pixel. A step of an 8-bit picture is 0.004.
    static let rounding = 1.5e-3

    static let reference = ReferenceRenderer(camera: camera, background: [0.2, 0.4, 0.6])

    static func doubles(_ splats: [Splat], rest: [Float] = []) -> [Double]
    {
        splats.enumerated().flatMap { i, splat in
            (splat.floats + (rest.isEmpty ? [Float](repeating: 0, count: 45) : Array(rest[i * 45..<(i + 1) * 45]))).map(Double.init)
        }
    }

    static func worstError(_ image: [SIMD4<Float>], _ expected: [SIMD3<Double>]) -> Double
    {
        guard image.count == expected.count else
        {
            return .infinity
        }
        return zip(image, expected).map { a, b in
            let d = SIMD3<Double>(Double(a.x), Double(a.y), Double(a.z)) - b
            return max(abs(d.x), abs(d.y), abs(d.z))
        }.max()!
    }

    @Test func imageMatchesReference() throws
    {
        let splats = Self.scene()
        let rest = Self.rest(count: splats.count)
        let image = try rasterizer.render(splats, rest: rest, camera: Self.camera, settings: Self.exact)
        #expect(Self.worstError(image, Self.reference.render(Self.doubles(splats, rest: rest))) < Self.rounding)
    }

    @Test func defaultCutoffsStayCloseToReference() throws
    {
        let splats = Self.scene(count: 200)
        var settings = RenderSettings()
        settings.background = Self.exact.background
        let image = try rasterizer.render(splats, camera: Self.camera, settings: settings)
        #expect(Self.worstError(image, Self.reference.render(Self.doubles(splats))) < 0.05)
    }

    @Test func splatsBehindTheCameraLeaveOnlyBackground() throws
    {
        var splat = Self.scene(count: 1)[0]
        splat.position = [0, 0, -4]
        let image = try rasterizer.render([splat], camera: Self.camera, settings: Self.exact)
        #expect(image.count == 43 * 35)
        #expect(image.allSatisfy { $0 == SIMD4(0.2, 0.4, 0.6, 1) })
    }

    /// Most are behind the camera. Enough are not to need more than one level of sums.
    @Test func splatsBehindTheCameraDontChangeTheOthers() throws
    {
        let seen = Self.scene(count: 3000)
        let hidden = Self.scene(count: 6000, seed: 8).map { splat in
            var splat = splat
            splat.position.z = -splat.position.z
            return splat
        }
        let mixed = seen.enumerated().flatMap { [hidden[$0.offset * 2], $0.element, hidden[$0.offset * 2 + 1]] }
        let image = try rasterizer.render(mixed, camera: Self.camera, settings: Self.exact)
        #expect(try image == rasterizer.render(seen, camera: Self.camera, settings: Self.exact))
        #expect(Self.worstError(image, Self.reference.render(Self.doubles(mixed))) < 0.05)
    }

    @Test func gradientsMatchFiniteDifferences() throws
    {
        let splats = Self.scene()
        let rest = Self.rest(count: splats.count)
        let target = Self.reference.render(Self.doubles(Self.scene(seed: 99)))
        let expected = Self.reference.numericalGradient(Self.doubles(splats, rest: rest), target: target)
        let all = try rasterizer.gradients(splats, rest: rest, camera: Self.camera, settings: Self.exact) { image in
            zip(image, target).map { SIMD4($0.x - Float($1.x), $0.y - Float($1.y), $0.z - Float($1.z), 0) }
        }
        let actual = withoutMotion(all)
        try #require(actual.count == expected.count)
        let groups = [
            "position": 0..<3, "logScale": 3..<6, "rotation": 6..<10, "opacity": 10..<11, "dc": 11..<14,
            "degree 1": 14..<23, "degree 2": 23..<38, "degree 3": 38..<59
        ]
        for (name, range) in groups
        {
            let indices = expected.indices.filter { range.contains($0 % ReferenceRenderer.width) }
            let largest = indices.map { abs(expected[$0]) }.max()!
            let worst = indices.map { abs(expected[$0] - Double(actual[$0])) }.max()!
            #expect(largest > 1e-3, "\(name) gradient is too small to test")
            #expect(worst / largest < 4e-3, "\(name): worst error \(worst), largest gradient \(largest)")
        }
    }

    /// Depth goes through the same steps as colors, and pulls splats nearer or farther.
    @Test func nearnessGradientsMatchFiniteDifferences() throws
    {
        let splats = Self.scene()
        let reference = ReferenceRenderer(camera: Self.camera, background: .zero, nearness: 3)
        var settings = Self.exact
        settings.background = .zero
        settings.nearness = 3
        let target = reference.render(Self.doubles(Self.scene(seed: 99)))
        let expected = reference.numericalGradient(Self.doubles(splats), target: target)
        var image: [SIMD4<Float>] = []
        let actual = withoutMotion(
            try rasterizer.gradients(splats, camera: Self.camera, settings: settings) {
                image = $0
                return zip($0, target).map { SIMD4($0.x - Float($1.x), 0, 0, 0) }
            })
        #expect(Self.worstError(image, reference.render(Self.doubles(splats))) < Self.rounding)
        for (name, range) in ["position": 0..<3, "logScale": 3..<6, "rotation": 6..<10, "opacity": 10..<11]
        {
            let indices = expected.indices.filter { range.contains($0 % ReferenceRenderer.width) }
            let largest = indices.map { abs(expected[$0]) }.max()!
            #expect(largest > 1e-3 && indices.allSatisfy { abs(expected[$0] - Double(actual[$0])) < 4e-3 * largest }, "\(name)")
        }
        #expect(actual.enumerated().allSatisfy { $0.offset % ReferenceRenderer.width < 11 || $0.element == 0 })
    }

    /// Slices of 3 splats, so nearly every tile is cut, and most lists do not divide evenly.
    @Test func cuttingLongListsIntoSlicesChangesNothing() throws
    {
        let splats = Self.scene(count: 200)
        let rest = Self.rest(count: 200)
        var settings = Self.exact
        var results: [(image: [SIMD4<Float>], gradients: [Float])] = []
        for length in [100_000, 3]
        {
            settings.sliceLength = length
            var image: [SIMD4<Float>] = []
            let gradients = try rasterizer.gradients(splats, rest: rest, camera: Self.camera, settings: settings) {
                image = $0
                return $0.indices.map { SIMD4(sin(Float($0)), cos(Float($0) * 0.7), sin(Float($0) * 1.3), 0) }
            }
            results.append((image, gradients))
        }
        #expect(rasterizer.pairCount > 1000)
        let whole = results[0]
        let cut = results[1]
        #expect(zip(whole.image, cut.image).allSatisfy { Double(simd_reduce_max(simd_abs($0 - $1))) < 2 * Self.rounding })
        let largest = whole.gradients.map { abs($0) }.max()!
        #expect(largest > 0 && zip(whole.gradients, cut.gradients).allSatisfy { abs($0 - $1) < 4e-3 * largest })
    }

    /// Slices are drawn as if nothing were in front of them, but get gradients only where light still comes through. That may not take them
    /// farther from the gradients without any cutoff than whole lists are.
    @Test(arguments: [UInt64(7), 8, 9]) func slicesLoseNothingBehindOpaqueSplats(seed: UInt64) throws
    {
        let splats = Self.scene(count: 400, seed: seed).map { splat in
            var splat = splat
            splat.opacityLogit = 2
            return splat
        }
        func gradients(sliceLength: Int, stop: Float) throws -> [Float]
        {
            var settings = RenderSettings()
            settings.sliceLength = sliceLength
            settings.stopTransmittance = stop
            return try rasterizer.gradients(splats, camera: Self.camera, settings: settings) {
                $0.indices.map { SIMD4(sin(Float($0)), cos(Float($0) * 0.7), sin(Float($0) * 1.3), 0) }
            }
        }
        let usual = RenderSettings().stopTransmittance
        let exact = try gradients(sliceLength: 100_000, stop: 0)
        func error(sliceLength: Int, stop: Float) throws -> Float
        {
            let found = try gradients(sliceLength: sliceLength, stop: stop)
            return zip(exact, found).reduce(0) { $0 + abs($1.0 - $1.1) } / exact.reduce(0) { $0 + abs($1) }
        }
        let whole = try error(sliceLength: 100_000, stop: usual)
        let cut = try error(sliceLength: 8, stop: usual)
        let rounding = try error(sliceLength: 8, stop: 0)
        #expect(cut < whole + rounding)
    }

    /// Views skip 32 splats at once where a box says that they see none of them. Many thin ones here just reach into the frame.
    @Test(arguments: [Float(1), 0.25]) func boxesHideNothingThatShows(coverage: Float) throws
    {
        let device = rasterizer.gpu.device
        var splats = Self.scene(count: 4000, seed: 5).map { splat in
            var splat = splat
            splat.position = splat.position * [6, 6, 2] - [0, 0, 4]
            splat.logScale.x += 1
            return splat
        }
        splats.sort { ($0.position.x * 2).rounded() * 100 + $0.position.y < ($1.position.x * 2).rounded() * 100 + $1.position.y }
        let model = try SplatModel(device: device, geometry: splats.flatMap(\.floats), rest: nil)
        var settings = RenderSettings()
        settings.coverage = coverage
        var skipped = 0
        for turn in 0..<12
        {
            let camera = Camera(
                rotation: ([cos(Float(turn) / 2), 0, sin(Float(turn) / 2)], [0, 1, 0], [-sin(Float(turn) / 2), 0, cos(Float(turn) / 2)]),
                translation: [0.1, -0.05, 0.3], focal: [45, 48], center: [21, 17], width: 43, height: 35)
            let (pass, image) = try rasterizer.render(model, camera: camera, degree: 0, settings: settings)
            let pixels = image.array(of: SIMD4<Float>.self, count: 43 * 35)
            let seen = pass.visibleCount
            let boxes = model.boxes
            let floats = model.boxes!.contents().assumingMemoryBound(to: Float.self)
            let endless = try #require(device.makeBuffer(length: boxes!.length))
            for box in 0...model.count / 32
            {
                let row = endless.contents().assumingMemoryBound(to: Float.self) + box * 7
                row.update(from: floats + box * 7, count: 6)
                row[6] = .infinity
            }
            model.boxes = endless
            let (all, expected) = try rasterizer.render(model, camera: camera, degree: 0, settings: settings)
            #expect(seen == all.visibleCount && seen > 0)
            #expect(pixels == expected.array(of: SIMD4<Float>.self, count: 43 * 35))
            model.boxes = boxes
            skipped += model.count - seen
        }
        #expect(skipped > 4000)
    }

    /// A long diagonal splat touches few of the tiles in its bounding box.
    @Test func onlyTilesTouchedByTheEllipseAreListed() throws
    {
        let camera = Camera(focal: [200, 200], center: [128, 128], width: 256, height: 256)
        let q = Float(sin(Double.pi / 8))
        let w = Float(cos(Double.pi / 8)) // 45 degrees about the view axis
        let splat = Splat(
            position: [0, 0, 2], logScale: [log(0.3), log(0.004), log(0.004)], rotation: [w, 0, 0, q],
            opacityLogit: 4, dc: [1, 1, 1])
        var settings = RenderSettings()
        settings.minAlpha = 1 / 256
        let image = try rasterizer.render([splat], camera: camera, settings: settings)
        let lit = Set(image.indices.filter { image[$0].w < 1 }.map { $0 / 256 / 8 * 16 + $0 % 256 / 16 })
        #expect(lit.count > 20)
        #expect(rasterizer.pairCount >= lit.count && rasterizer.pairCount < lit.count * 2)
        #expect(rasterizer.pairCount < 16 * 32 / 4)

        settings.coverage = 0.25 // InstantGS's compact boxes: half the radius
        _ = try rasterizer.render([splat], camera: camera, settings: settings)
        #expect(rasterizer.pairCount < lit.count * 2 / 3)
    }
}
