import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// 20 photos around Truck show it from sides that share too little for SIFT. Each side holds together by itself.
@Suite(.enabled(if: Benchmark.isDownloaded)) struct GuessedGroupTests
{
    private static let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck")

    /// Cameras about as wrong as the network's
    @Test func sidesStayWhereGoodCamerasSawThem() throws
    {
        let (result, errors) = try refine(wrongBy: 0.5)
        #expect(result.views.count >= 14, "\(result.views.count)")
        #expect(errors.rotationErrors.max()! < 2 && errors.positionErrors.max()! < 0.05, "\(errors)")
    }

    /// A photo in the wrong place is worse than none.
    @Test func sidesAreLeftOutIfCamerasWereWrong() throws
    {
        let (result, errors) = try refine(wrongBy: 5)
        #expect(!result.leftOut.isEmpty)
        #expect(errors.positionErrors.max()! < 0.05, "\(errors)")
    }

    private func refine(wrongBy degrees: Float) throws -> (CameraRefiner.Result, PoseComparison)
    {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        let views = (0..<20).map { scene.train[$0 * scene.train.count / 20] }
        var random = SeededRandom(state: 4)
        let start = views.map { view -> Camera in
            let axis = simd_normalize(SIMD3<Float>.random(in: -1...1, using: &random))
            let turn = simd_quatf(angle: degrees * .pi / 180, axis: axis)
            return Similarity(scale: 1, rotation: turn, translation: view.camera.position - turn.act(view.camera.position))
                .applied(to: view.camera)
        }
        let pairs = views.indices.flatMap { a in (a + 1..<views.count).map { (a, $0) } }
        let refiner = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!)
        let result = try refiner.refine(views.map(\.url), cameras: start, pairs: pairs)
        return (result, PoseComparison(estimated: result.views.map(\.camera), reference: result.photos.map { views[$0].camera }))
    }
}
