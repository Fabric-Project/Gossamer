import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// Photos that are parts of larger ones, through all of camera refinement: from pictures to cameras.
@Suite(.serialized) struct WholeRefinerTests
{
    private typealias Place = (turn: simd_float3x3, shift: SIMD3<Float>)

    private static let room = PaintedRoom()

    /// Where whole photos were taken: near the middle of the room, turned any way
    private static func places(_ count: Int, turn: Float, using random: inout SeededRandom) -> [Place]
    {
        (0..<count).map { _ in
            let axis = simd_normalize(SIMD3<Float>.random(in: -1...1, using: &random))
            let turn = simd_float3x3(simd_quatf(angle: .random(in: -turn...turn, using: &random), axis: axis))
            let position = SIMD3<Float>.random(in: -1...1, using: &random) * SIMD3(1.5, 0.8, 1.5)
            return (turn, -(turn * position))
        }
    }

    /// Slightly wrong, as the network's cameras are
    private static func nudged(_ place: Place, using random: inout SeededRandom) -> Place
    {
        let axis = simd_normalize(SIMD3<Float>.random(in: -1...1, using: &random))
        let turn = simd_float3x3(simd_quatf(angle: 0.02, axis: axis)) * place.turn
        return (turn, turn * (place.turn.transpose * place.shift) + SIMD3<Float>.random(in: -0.05...0.05, using: &random))
    }

    private static func camera(_ cut: Cut, _ place: Place) -> Camera
    {
        let rows = (cut.side.turn * place.turn).transpose
        return Camera(
            rotation: (rows[0], rows[1], rows[2]), translation: cut.side.turn * place.shift, focal: SIMD2(repeating: cut.focal),
            center: cut.center, width: cut.width, height: cut.height)
    }

    /// `bends` is per cut. Every third photo starts without a camera.
    private static func refine(
        _ places: [Place], _ cuts: [Cut], fisheye: Fisheye?, using random: inout SeededRandom, overlaps: Bool = false,
        bend: @Sendable (Cut, SIMD3<Float>) -> SIMD3<Float>?
    ) throws -> CameraRefiner.Result
    {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let processor = try ImageProcessor(gpu: GPU(device: device))
        var shots: [CameraRefiner.Shot] = []
        var images: [PixelImage] = []
        for (rig, place) in places.enumerated()
        {
            let start = nudged(place, using: &random)
            for cut in cuts
            {
                shots.append(
                    .init(
                        url: URL(filePath: "/room/\(rig)"), start: rig % 3 == 2 ? nil : camera(cut, start), guess: camera(cut, start),
                        lens: 0, rig: rig, turn: cut.side.turn, fisheye: fisheye))
                images.append(try processor.upload(room.photo(camera(cut, place)) { bend(cut, $0) }))
            }
        }
        let pairs = shots.indices.flatMap { a in
            shots.indices.filter { $0 > a && shots[$0].rig != shots[a].rig }.map { (a, $0) }
        }
        return try CameraRefiner(device: device).refine(shots, pairs: pairs, bends: true, overlaps: overlaps) { body in
            try body(images.enumerated().map { ($0.offset, $0.element) })
        }
    }

    /// The sides of a photo must be where they were relative to each other, and all of them where they belong.
    private static func check(_ result: CameraRefiner.Result, _ places: [Place], _ cuts: [Cut], degrees: Double)
    {
        #expect(result.leftOut.isEmpty, "\(result.leftOut)")
        let truth = places.flatMap { place in cuts.map { camera($0, place) } }
        let comparison = PoseComparison(estimated: result.views.map(\.camera), reference: result.photos.map { truth[$0] })
        #expect(
            Double(comparison.rotationErrors.max()!) < degrees && comparison.positionErrors.max()! < 0.01,
            "\(comparison.rotationErrors.max()!) \(comparison.positionErrors.max()!)")
        for (view, photo) in zip(result.views, result.photos)
        {
            let first = result.photos.firstIndex(of: photo / cuts.count * cuts.count)!
            #expect(simd_distance(view.camera.position, result.views[first].camera.position) < 1e-3)
        }
    }

    @Test func findsWherePanoramasWereTaken() throws
    {
        var random = SeededRandom(state: 31)
        let places = Self.places(6, turn: 3, using: &random)
        let cuts = Panorama.cuts(width: 1200)
        let result = try Self.refine(places, cuts, fisheye: nil, using: &random) { $1 }
        Self.check(result, places, cuts, degrees: 0.1)
        #expect(result.views.allSatisfy { $0.camera.focal == SIMD2(repeating: cuts[0].focal) }, "what is known exactly stays")
    }

    /// Matching the photos without a camera while the others are solved for only saves time.
    @Test func overlappingStagesChangesNothing() throws
    {
        let results = try [false, true].map { overlaps -> CameraRefiner.Result in
            var random = SeededRandom(state: 31)
            let places = Self.places(6, turn: 3, using: &random)
            return try Self.refine(places, Panorama.cuts(width: 1200), fisheye: nil, using: &random, overlaps: overlaps) { $1 }
        }
        #expect(results[0].photos == results[1].photos)
        #expect(results[0].views.map(\.camera.translation) == results[1].views.map(\.camera.translation))
        #expect(results[0].points.map(\.position) == results[1].points.map(\.position))
    }

    @Test func findsFisheyeCamerasAndTheirLens() throws
    {
        var random = SeededRandom(state: 32)
        let places = Self.places(9, turn: 0.5, using: &random)
        let guess = Fisheye(width: 640, height: 500)
        var lens = guess
        lens.focal *= 1.05
        lens.distortion = Distortion(k1: -0.03, k2: 0)
        let truth = lens
        let cuts = guess.cuts()
        // Parts are cut with the lens as guessed, so they look bent.
        let result = try Self.refine(places, cuts, fisheye: guess, using: &random) { cut, direction in
            let whole = cut.side.turn.transpose * direction
            return guess.sees(whole) ? cut.side.turn * truth.ray(guess.project(whole)) : nil
        }
        Self.check(result, places, cuts, degrees: 0.2)
        let found = try #require(result.fisheyes[0])
        for angle in [Float(0.2), 0.5, 0.8]
        {
            let direction = SIMD3(sin(angle), 0, cos(angle))
            #expect(simd_distance(found.project(direction) - found.center, truth.project(direction) - truth.center) < 1.5, "\(found)")
        }
    }
}
