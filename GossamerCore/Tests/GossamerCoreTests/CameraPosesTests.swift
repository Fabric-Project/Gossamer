import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct CameraPosesTests
{
    private let gpu = try! GPU(device: MTLCreateSystemDefaultDevice()!)

    @Test func shiftsMoveCamerasLikeTheWorld()
    {
        let camera = Self.camera(1)
        let shift = CameraPoses.Shift().after(turning: [0.1, -0.2, 0.05], around: [1, 2, 3], moving: [0.3, 0, -0.1])
            .after(turning: [0, 0.1, 0.3], around: [0, 1, 0], moving: [0, 0.2, 0])
        let point = SIMD3<Double>(0.2, 0.3, -0.4)
        let moved = SIMD3<Float>(shift.turn * point + shift.move)
        let (one, two) = (camera.project(moved)!, shift.applied(to: camera).project(SIMD3<Float>(point))!)
        #expect(simd_distance(one, two) < 1e-3)
    }

    /// If all moved alike, splats would just follow.
    @Test func camerasStayCentered()
    {
        var poses = CameraPoses((0..<4).map { ($0, Self.camera($0)) }, distance: 3)
        for _ in 0..<200
        {
            poses.update((0..<4).map { ($0, .init(turn: [1, 0.5, 0], move: [-1, 0, $0 == 0 ? 1 : 0])) }, rate: 1)
        }
        let moved = (0..<4).map { poses.shifts[$0].applied(to: Self.camera($0)).position - Self.camera($0).position }
        #expect(simd_length(moved.reduce(.zero, +)) < 1e-3)
        #expect(simd_length(poses.shifts.reduce(.zero) { $0 + $1.angles }) < 1e-3)
        #expect(simd_length(moved[0] - moved[1]) > 0.1)
    }

    /// Also for splats that move, whose harmonics show another color from elsewhere
    @Test func slopesMatchFiniteDifferences() throws
    {
        let rasterizer = try Rasterizer(gpu: gpu)
        let (splats, motion) = MotionTests.scene()
        let (camera, settings) = (MotionTests.camera, MotionTests.settings)
        var random = SeededRandom(state: 9)
        let rest = (0..<splats.count * SplatModel.restCount).map { _ in Float.random(in: -0.15...0.15, using: &random) }
        func weight(_ i: Int) -> SIMD4<Float>
        {
            SIMD4(Float(i % 86) / 43 - 1, Float(i / 86) / 35 - 1, 0.5, 0)
        }
        let model = try SplatModel(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, motion: motion)
        func loss(_ shift: CameraPoses.Shift) throws -> Double
        {
            let image = try rasterizer.render(model, camera: shift.applied(to: camera), degree: 3, settings: settings).1
            return image.array(of: SIMD4<Float>.self, count: 86 * 70).enumerated().reduce(0) { $0 + Double(simd_dot($1.element, weight($1.offset))) }
        }
        let pivot = SIMD3<Double>(0.3, -0.2, 0.4) // Elsewhere than the camera
        let (pass, _) = try rasterizer.render(model, camera: camera, degree: 3, settings: settings)
        _ = try rasterizer.encodeBackward([pass], imageGradients: [gpu.upload((0..<86 * 70).map(weight), as: "weights")])
        let slopes = try PoseSlopes(gpu: gpu)
        try slopes.encode(model, passes: [pass], rasterizer: rasterizer, pivots: [pivot])
        let found = try slopes.read(1)[0]
        let quarters = try (0..<4).map { first in
            try slopes.encode(model, passes: [pass], rasterizer: rasterizer, pivots: [pivot], every: 4, from: first)
            return try slopes.read(1)[0]
        }
        #expect(simd_distance(quarters.reduce(.zero) { $0 + $1.turn }, found.turn) < 1e-3 * simd_length(found.turn))
        #expect(simd_distance(quarters.reduce(.zero) { $0 + $1.move }, found.move) < 1e-3 * simd_length(found.move))
        for k in 0..<6
        {
            func at(_ d: Double) throws -> Double
            {
                var (turn, move) = (SIMD3<Double>.zero, SIMD3<Double>.zero)
                if k < 3 { turn[k] = d } else { move[k - 3] = d }
                return try loss(CameraPoses.Shift().after(turning: turn, around: pivot, moving: move))
            }
            let expected = (try at(5e-3) - at(-5e-3)) / 1e-2
            let value = k < 3 ? found.turn[k] : found.move[k - 3]
            let size = max(simd_length(k < 3 ? found.turn : found.move), 1)
            #expect(abs(value - expected) < 0.03 * size, "value \(k): found \(value), expected \(expected)")
        }
    }

    /// One of seven cameras is 1.1° and 0.06 units from where it was found.
    @Test func findsTheCameraInTheWrongPlace() throws
    {
        let truth = (0..<7).map(Self.camera)
        let wrong = CameraPoses.Shift().after(turning: [0.012, 0.015, 0], around: SIMD3<Double>(truth[3].position), moving: [0.05, -0.03, 0])
        func train(adjusts: Bool) throws -> (error: Float, match: Double)
        {
            let scene = Self.scene()
            let photos = try truth.indices.map { i in
                TrainingPhoto(image: try picture(scene, truth[i]), camera: i == 3 ? wrong.applied(to: truth[i]) : truth[i])
            }
            var options = TrainingOptions()
            options.steps = 2000
            options.adjustsCameras = adjusts
            let points = scene.map { ColmapScene.Point(position: $0.position, color: [128, 128, 128]) }
            let trainer = try Trainer(gpu: gpu, photos: photos, points: points, options: options)
            try trainer.train()
            let found = trainer.poses?.shifts[3].applied(to: photos[3].camera) ?? photos[3].camera
            let places = points.compactMap { point in found.project(point.position).map { simd_distance($0, truth[3].project(point.position)!) } }
            return (places.sorted()[places.count / 2], try trainer.photoMatch())
        }
        let (before, after) = (try train(adjusts: false), try train(adjusts: true))
        print("camera in the wrong place: \(before) -> \(after)")
        #expect(before.error > 1.5 && after.error < 0.4 * before.error)
        #expect(after.match > before.match)
    }

    private func picture(_ splats: [Splat], _ camera: Camera) throws -> PixelImage
    {
        let image = try Rasterizer(gpu: gpu).render(splats, camera: camera, settings: RenderSettings())
        let bytes = image.flatMap { pixel in (0..<3).map { UInt8(min(max(pixel[$0], 0), 1) * 255) } + [255] }
        return try ImageProcessor(gpu: gpu).upload(Photo(width: camera.width, height: camera.height, rgba: bytes))
    }

    private static func scene() -> [Splat]
    {
        var random = SeededRandom(state: 4)
        func r(_ range: ClosedRange<Float>) -> Float
        {
            .random(in: range, using: &random)
        }
        return (0..<400).map { _ in
            Splat(
                position: [r(-1.1...1.1), r(-0.8...0.8), r(-1...1)], logScale: .init(repeating: r(-3.4...(-2.6))), rotation: [1, 0, 0, 0],
                opacityLogit: 3, dc: [r(-1.5...1.5), r(-1.5...1.5), r(-1.5...1.5)])
        }
    }

    private static func camera(_ number: Int) -> Camera
    {
        let angle = Float(number) * 0.3 - 0.9
        let (c, s) = (cos(angle), sin(angle))
        return Camera(rotation: ([c, 0, s], [0, 1, 0], [-s, 0, c]), translation: [0, 0, 3], focal: [220, 220], center: [120, 90], width: 240, height: 180)
    }
}
