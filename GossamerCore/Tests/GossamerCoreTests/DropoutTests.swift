import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct DropoutTests
{
    /// What is left out must not make pictures darker, or splats would end up too opaque.
    @Test func picturesStayAsBrightOnAverage() throws
    {
        let rasterizer = try Rasterizer(gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        let camera = Camera(translation: [0, 0, 3], focal: [60, 60], center: [32, 32], width: 64, height: 64)
        let splats = Self.faintSplats(600)
        func brightness(_ dropout: Float, seed: UInt32) throws -> Float
        {
            var settings = MotionTests.settings // Without the cutoff, which more opaque splats reach farther out
            settings.dropout = dropout
            settings.seed = seed
            return try rasterizer.render(splats, camera: camera, settings: settings).reduce(0) { $0 + $1.x }
        }
        let whole = try brightness(0, seed: 0)
        let parts = try (0..<60).map { try brightness(0.3, seed: $0 * 977) }
        #expect(abs(parts.reduce(0, +) / 60 / whole - 1) < 0.02)
        #expect(Set(parts).count > 50)
    }

    @Test func onlyFewCamerasDropSplats()
    {
        var options = TrainingOptions()
        #expect(options.dropout(cameras: 5) == TrainingOptions.usualDropout)
        #expect(options.dropout(cameras: TrainingOptions.manyCameras) == 0)
        options.dropout = 0.1
        #expect(options.dropout(cameras: 500) == 0.1)
        options.dropout = 1
        #expect(options.dropout(cameras: 5) < 1)
    }

    private struct Enough: Error {}

    /// Else a comparison with and without dropout would also compare two orders. So little leaves out nothing.
    @Test func photosComeInTheSameOrder() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let processor = try ImageProcessor(gpu: gpu)
        func losses(dropout: Float) throws -> [Double]
        {
            let photos = try (0..<7).map { i in
                let gray = UInt8(i * 40)
                let picture = Photo(width: 64, height: 64, rgba: (0..<64 * 64).flatMap { _ in [gray, gray, gray, 255] })
                let camera = Camera(translation: [Float(i) * 0.1, 0, 3], focal: [60, 60], center: [32, 32], width: 64, height: 64)
                return TrainingPhoto(image: try processor.upload(picture), camera: camera)
            }
            let points = Self.faintSplats(600).map { ColmapScene.Point(position: $0.position, color: [128, 128, 128]) }
            var options = TrainingOptions()
            options.dropout = dropout
            let trainer = try Trainer(gpu: gpu, photos: photos, points: points, options: options)
            var found: [Double] = []
            try? trainer.train { _ in
                found.append(trainer.meanLoss(1))
                if found.count == 40
                {
                    throw Enough()
                }
            }
            return found
        }
        let (without, with) = (try losses(dropout: 0), try losses(dropout: 1e-9))
        #expect(without.count == 40 && Set(without).count > 10)
        #expect(zip(without, with).allSatisfy { abs($0 - $1) < 0.01 * abs($0) + 1e-6 })
    }

    private static func faintSplats(_ count: Int) -> [Splat]
    {
        var random = SeededRandom(state: 6)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &random)
        }
        return (0..<count).map { _ in
            Splat(
                position: [r(-1.4...1.4), r(-1.4...1.4), r(-0.1...0.1)], logScale: .init(repeating: -3), rotation: [1, 0, 0, 0],
                opacityLogit: -3.5, dc: [1, 1, 1])
        }
    }
}
