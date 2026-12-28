import Foundation
import Testing
import simd

@testable import GossamerCore

@Suite(.enabled(if: Benchmark.isDownloaded)) struct PoseComparisonTests
{
    static let cameras = try! ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images").train.map(
        \.camera)

    @Test func movedAndScaledCamerasMatchExactly()
    {
        let move = Similarity(scale: 0.3, rotation: simd_quatf(angle: 2.1, axis: simd_normalize([1, -2, 0.5])), translation: [3, -1, 7])
        let result = PoseComparison(estimated: Self.cameras.map(move.applied(to:)), reference: Self.cameras)
        #expect(result.rotationErrors.max()! < 0.05)
        #expect(result.positionErrors.max()! < 1e-4)
        #expect(result.auc30 > 0.99)
        #expect(abs(result.alignment.scale - 1 / 0.3) < 1e-3)
        #expect(result.focalRatio == 1)
    }

    @Test func errorsAreMeasuredInDegrees()
    {
        let turn = simd_float3x3(simd_quatf(angle: 5 * .pi / 180, axis: [0, 1, 0]))
        // Every other camera looks 5 degrees to the side, from the same place.
        let turned = Self.cameras.enumerated().map { i, camera -> Camera in
            guard i % 2 == 0 else
            {
                return camera
            }
            let r = turn * simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2])
            let rows = r.transpose
            return Camera(
                rotation: (rows[0], rows[1], rows[2]), translation: turn * camera.translation, focal: camera.focal,
                center: camera.center, width: camera.width, height: camera.height)
        }
        let result = PoseComparison(estimated: turned, reference: Self.cameras)
        #expect(result.positionErrors.max()! < 1e-4)
        #expect(result.rotationErrors.enumerated().allSatisfy { abs($1 - ($0 % 2 == 0 ? 5 : 0)) < 0.1 })
        #expect(result.auc30 > 0.8 && result.auc30 < 0.95)
    }
}
