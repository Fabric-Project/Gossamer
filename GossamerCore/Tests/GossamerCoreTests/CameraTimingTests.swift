import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct CameraTimingTests
{
    private static let width = 160, height = 120, frameRate = 30.0, frameCount = 20

    @Test func delaysStayCenteredAndWithinTheLimit()
    {
        var timing = CameraTiming(clocks: 3, limit: 0.01)
        for _ in 0..<1000
        {
            timing.update([(0, 1), (1, -1), (2, -1), (2, -1)], rate: 1e-3)
        }
        #expect(abs(timing.delays.reduce(0, +)) < 1e-9)
        #expect(timing.delays[0] < -0.005 && timing.delays[1] > 0)
        #expect(timing.delays.allSatisfy { abs($0) <= 0.01 + 1e-12 })
    }

    /// Such as those of cameras that are held out
    @Test func unusedClocksDontCount()
    {
        var timing = CameraTiming(clocks: 3, limit: 0.01)
        for _ in 0..<20
        {
            timing.update([(0, 1), (2, -1)], rate: 1e-4)
        }
        #expect(timing.delays[1] == 0 && abs(timing.delays[0] + timing.delays[2]) < 1e-12 && timing.delays[2] > 0.001)
    }

    @Test func nothingMovesBeforeItsTime()
    {
        var timing = CameraTiming(clocks: 2, limit: 0.01)
        timing.update([(0, 1), (1, -1)], rate: Schedule().timingRate(100))
        #expect(timing.delays == [0, 0])
    }

    /// The optimizer's sum per view is the slope of the loss with the view's time.
    @Test func slopesMatchThoseOfTheSplats() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let rasterizer = try Rasterizer(gpu: gpu)
        let (splats, motion) = MotionTests.scene()
        let (camera, settings) = (MotionTests.camera, MotionTests.settings)
        func weight(_ i: Int) -> SIMD4<Float>
        {
            SIMD4(Float(i % 86) / 43 - 1, Float(i / 86) / 35 - 1, 0.5, 0)
        }
        let gradient = try rasterizer.gradients(splats, motion: motion, camera: camera, settings: settings) { $0.indices.map(weight) }
        let expected = -splats.indices.reduce(Float(0)) { $0 + gradient[$1 * 64 + 62] }

        let state = try TrainingState(device: gpu.device, geometry: splats.flatMap(\.floats), rest: nil, motion: motion, step: 0)
        var passes = [try rasterizer.encodeProjection(state.model, camera: camera, degree: 0, settings: settings, slot: 0, slots: 1)]
        _ = try rasterizer.encodeRender(&passes)
        let weights = try gpu.upload((0..<camera.width * camera.height).map(weight), as: "weights")
        _ = try rasterizer.encodeBackward(passes, imageGradients: [weights])
        let slopes = try gpu.buffer("timeSlopes", length: 16 * 4)
        memset(slopes.contents(), 0, 16 * 4)
        let rates = LearningRates(position: 0, scale: 0, rotation: 0, opacity: 0, dc: 0, rest: 0)
        try Optimizer(gpu: gpu).encodeStep(
            state, passes: passes, rasterizer: rasterizer, step: 1, rates: rates, penalties: Penalties(scale: 0, entropy: 0),
            collectsStatistics: false, timeSlopes: slopes)
        let found = slopes.contents().assumingMemoryBound(to: Float.self)[0]
        #expect(abs(expected) > 1e-3 && abs(found - expected) < 0.01 * abs(expected), "found \(found), expected \(expected)")
    }

    /// Five cameras film balls that fly around. One of them started 12 ms later than it says.
    @Test func findsTheCameraWhoseClockIsOff() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let error: Float = 0.012
        let scene = Self.scene()
        let photos = try Self.photos(gpu, scene) { clock in clock == 1 ? error : 0 }
        var options = TrainingOptions()
        options.steps = 2000
        options.learnsTiming = true
        let start = MovingScene(points: Self.points(scene), pointInterval: 0.1, frameCount: Self.frameCount, frameRate: Self.frameRate)
        let trainer = try Trainer(gpu: gpu, scene: start, photos: photos, options: options)
        try trainer.train()
        let delays = try #require(trainer.timing?.delays)
        let others = [0, 2, 3, 4].map { delays[$0] }
        let found = delays[1] - others.reduce(0, +) / 4
        print("clocks: \(delays)")
        #expect(abs(found - Double(error)) < 0.003, "found \(found) s")
        #expect(others.max()! - others.min()! < 0.004)
    }

    private static func scene() -> (splats: [Splat], motion: [Motion])
    {
        var random = SeededRandom(state: 3)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &random)
        }
        var splats: [Splat] = []
        var motion: [Motion] = []
        for _ in 0..<12
        {
            let center = SIMD3(r(-0.6...0.6), r(-0.5...0.5), r(-0.6...0.6))
            let velocity = SIMD3(r(-1.5...1.5), r(-1...1), r(-1.5...1.5))
            for _ in 0..<12
            {
                splats.append(
                    Splat(
                        position: center + [r(-0.12...0.12), r(-0.12...0.12), r(-0.12...0.12)], logScale: .init(repeating: r(-3.4...(-2.9))),
                        rotation: [1, 0, 0, 0], opacityLogit: 3, dc: [r(-1.5...1.5), r(-1.5...1.5), r(-1.5...1.5)]))
                motion.append(Motion(velocity: velocity, time: 0.33, logDuration: 2))
            }
        }
        for _ in 0..<80 // The room, which never moves
        {
            splats.append(
                Splat(
                    position: [r(-1.2...1.2), r(-0.9...0.9), r(-1.2...1.2)], logScale: .init(repeating: r(-3.2...(-2.6))), rotation: [1, 0, 0, 0],
                    opacityLogit: 3, dc: [r(-1.5...1.5), r(-1.5...1.5), r(-1.5...1.5)]))
            motion.append(.still)
        }
        return (splats, motion)
    }

    private static func points(_ scene: (splats: [Splat], motion: [Motion])) -> [MovingScene.Point]
    {
        let still = zip(scene.splats, scene.motion).filter { $1.isStill }.map { MovingScene.Point(position: $0.0.position, color: [128, 128, 128], time: nil) }
        return still + stride(from: 0, to: frameCount, by: 3).flatMap { frame in
            let time = Float(Double(frame) / frameRate)
            return zip(scene.splats, scene.motion).filter { !$1.isStill }.map { splat, path in
                MovingScene.Point(position: splat.position + (time - path.time) * path.velocity, color: [128, 128, 128], time: time)
            }
        }
    }

    private static func camera(_ number: Int) -> Camera
    {
        let angle = Float(number) * 0.45 - 0.9
        let (c, s) = (cos(angle), sin(angle))
        return Camera(
            rotation: ([c, 0, s], [0, 1, 0], [-s, 0, c]), translation: [0, 0, 3], focal: [150, 150], center: [80, 60], width: width, height: height)
    }

    /// `late` says by how much each clock is off.
    private static func photos(_ gpu: GPU, _ scene: (splats: [Splat], motion: [Motion]), late: (Int) -> Float) throws -> [TrainingPhoto]
    {
        let rasterizer = try Rasterizer(gpu: gpu)
        let processor = try ImageProcessor(gpu: gpu)
        return try (0..<5).flatMap { clock in
            try (0..<frameCount).map { frame in
                var camera = camera(clock)
                camera.time = Float(Double(frame) / frameRate) + late(clock)
                let image = try rasterizer.render(scene.splats, motion: scene.motion, camera: camera, settings: RenderSettings())
                let bytes = image.flatMap { pixel in (0..<3).map { UInt8(min(max(pixel[$0], 0), 1) * 255) } + [255] }
                camera.time -= late(clock)
                let photo = try processor.upload(Photo(width: width, height: height, rgba: bytes))
                return TrainingPhoto(image: photo, camera: camera, lens: clock, clock: clock)
            }
        }
    }
}
