import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct AlignmentTests
{
    private static let size = (width: 320, height: 240)

    /// Pictures with other colors, and from cameras that are all off by the same.
    @Test func findsWhereACameraWas() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let splats = Self.splats()
        let rasterizer = try Rasterizer(gpu: gpu)
        let processor = try ImageProcessor(gpu: gpu)
        let truth = Self.camera()
        let turn = SIMD3<Double>(0.01, 0.012, 0)
        let shift = CameraPoses.Shift().after(turning: turn, around: SIMD3<Double>(truth.position), moving: [0.03, -0.02, 0])
        let wrong = shift.applied(to: truth)
        let image = try rasterizer.render(splats, camera: truth, settings: RenderSettings())
        let bytes = image.flatMap { pixel -> [UInt8] in
            let color = simd_clamp(pixel * 0.8 + 0.05, .zero, .one) * 255
            return [UInt8(color.x), UInt8(color.y), UInt8(color.z), 255]
        }
        let photo = Photo(width: Self.size.width, height: Self.size.height, rgba: bytes)
        var options = TrainingOptions()
        options.degree = 0
        // Moves are in proportion to how far apart the cameras of the scene are.
        let others = try [-1, 0, 1].map { x -> TrainingPhoto in
            var camera = truth
            camera.translation.x = Float(x)
            return TrainingPhoto(image: try processor.upload(photo), camera: camera)
        }
        let trainer = try Trainer(gpu: gpu, photos: others, splats: splats, motion: nil, options: options)
        let found = try trainer.align(photo, wrong)
        let before = simd_distance(wrong.position, truth.position)
        let after = simd_distance(found.position, truth.position)
        let turned = simd_length(simd_cross(found.rotation.2, truth.rotation.2))
        print("alignment: off by \(before), then \(after), turned by \(turned)")
        #expect(after < 0.2 * before && turned < 0.003)
    }

    private static func camera() -> Camera
    {
        Camera(translation: [0, 0, 3], focal: [300, 300], center: [160, 120], width: size.width, height: size.height)
    }

    private static func splats() -> [Splat]
    {
        var random = SeededRandom(state: 3)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &random)
        }
        return (0..<400).map { _ in
            Splat(
                position: [r(-1.5...1.5), r(-1.2...1.2), r(-1...1)], logScale: .init(repeating: r(-3.4...(-2.6))), rotation: [1, 0, 0, 0],
                opacityLogit: 3, dc: [r(-1.5...1.5), r(-1.5...1.5), r(-1.5...1.5)])
        }
    }
}
