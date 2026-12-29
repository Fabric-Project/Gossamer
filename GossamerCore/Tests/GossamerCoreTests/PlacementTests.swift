import Foundation
import GossamerTracking
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite(.enabled(if: Benchmark.isDownloaded)) struct PlacementTests
{
    static let scene = try! ColmapScene(folder: RefineTests.folder, images: "images", holdOut: false)

    /// COLMAP's points seen by one of its cameras, with 40% of the positions wrong.
    @Test func findsACameraDespiteWrongMatches()
    {
        var random = SeededRandom(state: 4)
        for index in [0, 90, 200]
        {
            let camera = Self.scene.train[index].camera
            var points: [SIMD3<Float>] = []
            var positions: [SIMD2<Float>] = []
            for p in Self.scene.points.map(\.position).shuffled(using: &random) where points.count < 200
            {
                guard var at = camera.project(p), at.x > 0, at.y > 0, at.x < Float(camera.width), at.y < Float(camera.height) else
                {
                    continue
                }
                if points.count % 5 < 2
                {
                    at = SIMD2(.random(in: 0..<Float(camera.width), using: &random), .random(in: 0..<Float(camera.height), using: &random))
                }
                points.append(p)
                positions.append(at)
            }
            var start = camera
            start.rotation = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
            start.translation = .zero
            let found = CameraPlacement.place(start, points: points, positions: positions)
            #expect(found != nil && found!.inliers.count >= 120)
            guard let found else
            {
                continue
            }
            #expect(
                simd_distance(found.camera.position, camera.position) < 1e-3
                    && simd_distance(found.camera.rotation.2, camera.rotation.2) < 1e-4)
        }
    }

    @Test func refusesRandomMatches()
    {
        var random = SeededRandom(state: 5)
        let camera = Self.scene.train[0].camera
        let points = Self.scene.points.prefix(100).map(\.position)
        let positions = points.map { _ in SIMD2<Float>(.random(in: 0..<979, using: &random), .random(in: 0..<546, using: &random)) }
        #expect(CameraPlacement.place(camera, points: points, positions: positions) == nil)
    }

    /// Two sets of photos that share a single photo could still change size against each other.
    @Test func groupsAreOnlyRigidWithSharedPoints()
    {
        let left = [[Int]](repeating: [0, 1, 2], count: 30)
        let right = [[Int]](repeating: [2, 3, 4, 5], count: 40)
        #expect(CameraRefiner.rigidGroups(6, left + right) == [[2, 3, 4, 5], [0, 1, 2]])
        #expect(CameraRefiner.rigidGroups(6, left + right + [[Int]](repeating: [1, 2, 3], count: 25)) == [[0, 1, 2, 3, 4, 5]])
        #expect(CameraRefiner.rigidGroups(3, [[0, 1]]) == [])
    }

    /// Starting with a third of the cameras must lead to the same place as starting with all of them.
    @Test func placesPhotosWithoutACamera() throws
    {
        let reference = (0..<18).map { Self.scene.train[$0 * 2] }
        let urls = reference.map(\.url)
        let cameras = reference.map { Optional($0.camera) }
        let pairs = (0..<18).flatMap { i in (i + 1..<18).map { (i, $0) } }
        let refiner = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!)
        let all = try refiner.refine(urls, cameras: cameras, pairs: pairs)
        let some = try refiner.refine(urls, cameras: cameras.enumerated().map { $0 % 3 == 0 ? $1 : nil }, pairs: pairs)
        try #require(all.leftOut.isEmpty && some.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: some.views.map(\.camera), reference: all.views.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.05 && comparison.positionErrors.max()! < 0.005, "\(comparison)")
        let colmap = PoseComparison(estimated: some.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(colmap.rotationErrors.max()! < 0.5, "\(colmap)")
    }

    /// Two sets of photos, each right by itself, but the smaller one starts in the wrong place next to the other. Only trying
    /// again puts it where it belongs.
    @Test func placesASetThatStartsInTheWrongPlaceAgain() throws
    {
        // Neighbors only, so that most photos of the smaller set have nothing in common with the larger one.
        let reference = (0..<24).map { Self.scene.train[$0 * 2] }
        let pairs = (0..<24).flatMap { i in (i + 1..<min(i + 4, 24)).map { (i, $0) } }
        let wrong = Similarity(scale: 1, rotation: simd_quatf(angle: 0.75, axis: [0, 1, 0]), translation: [-6, 2, 0])
        let cameras = reference.enumerated().map { Optional($0 < 14 ? $1.camera : wrong.applied(to: $1.camera)) }
        let refiner = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!)
        let once = try refiner.refine(reference.map(\.url), cameras: cameras, pairs: pairs, retries: 0)
        #expect(once.photos == Array(0..<14))
        let again = try refiner.refine(reference.map(\.url), cameras: cameras, pairs: pairs, retries: 1)
        try #require(again.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: again.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.5, "\(comparison)")
    }

    /// One photo starts well away from its true place. Its neighbors must bring it back.
    @Test func correctsAPhotoThatStartsInTheWrongPlace() throws
    {
        let reference = (0..<12).map { Self.scene.train[$0 * 2] }
        let pairs = (0..<12).flatMap { i in (i + 1..<12).map { (i, $0) } }
        var cameras = reference.map { Optional($0.camera) }
        let turn = simd_float3x3(simd_quatf(angle: 0.5, axis: [0, 1, 0]))
        let rows = cameras[5]!.rotation
        cameras[5]!.rotation = (turn * rows.0, turn * rows.1, turn * rows.2)
        let result = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!).refine(reference.map(\.url), cameras: cameras, pairs: pairs)
        try #require(result.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: result.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.3 && comparison.positionErrors.max()! < 0.02, "\(comparison)")
    }
}
