import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// True cameras of real photos, seen in pairs.
@Suite(.enabled(if: Benchmark.isDownloaded)) struct PoseAveragingTests
{
    /// Pose of each camera relative to each other one, in the numbers the network gives. `change` may spoil some.
    private func relative(_ cameras: [Camera], confidence: Float = 5, _ change: (Int, Int, inout [Float]) -> Void = { _, _, _ in })
        -> [Float]
    {
        cameras.indices.flatMap { i in
            cameras.indices.flatMap { j -> [Float] in
                func matrix(_ c: Camera) -> simd_float3x3
                {
                    simd_float3x3(rows: [c.rotation.0, c.rotation.1, c.rotation.2])
                }
                let r = matrix(cameras[j]) * matrix(cameras[i]).transpose
                let t = cameras[j].translation - r * cameras[i].translation
                let q = simd_quatf(r)
                // The scale of a quaternion does not matter.
                var row =
                    [t.x, t.y, t.z, 2 * q.imag.x, 2 * q.imag.y, 2 * q.imag.z, 2 * q.real] + [Float](repeating: 0.1, count: 21) + [
                        confidence
                    ]
                if i != j
                {
                    change(i, j, &row)
                }
                return row
            }
        }
    }

    private func cameras() throws -> [Camera]
    {
        try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false).train.prefix(40)
            .map(\.camera)
    }

    private func errors(_ poses: [PoseAveraging.Pose], _ cameras: [Camera]) -> PoseComparison
    {
        let found = zip(poses, cameras).map { p, c in
            let r = simd_double3x3(p.rotation).transpose
            return Camera(
                rotation: (SIMD3<Float>(r[0]), SIMD3<Float>(r[1]), SIMD3<Float>(r[2])), translation: SIMD3<Float>(p.translation),
                focal: c.focal, center: c.center, width: c.width, height: c.height)
        }
        return PoseComparison(estimated: found, reference: cameras)
    }

    @Test func agreeingPairsGiveBackTheCameras() throws
    {
        let cameras = try cameras()
        let poses = PoseAveraging.solve(count: cameras.count, relative(cameras))
        #expect(simd_length(poses[0].translation) == 0 && abs(poses[0].rotation.real) > 0.999999, "the first camera is the origin")
        let result = errors(poses, cameras)
        #expect(result.rotationErrors.max()! < 0.05 && result.positionErrors.max()! < 0.002, "\(result)")
    }

    @Test func pairsWithoutConfidenceDoNotCount() throws
    {
        let cameras = try cameras()
        let pairs = relative(cameras) { i, j, row in
            guard abs(i - j) > 12 else
            {
                return
            }
            row[0] += 3
            row[3] = -row[4]
            row[28] = -4
        }
        let result = errors(PoseAveraging.solve(count: cameras.count, pairs), cameras)
        #expect(result.rotationErrors.max()! < 0.05 && result.positionErrors.max()! < 0.002, "\(result)")
    }

    /// Two halves that only doubtful pairs connect stay together by the best of those.
    @Test func doubtfulPairsConnectWhatNothingElseDoes() throws
    {
        let cameras = try cameras()
        let pairs = relative(cameras) { i, j, row in
            guard (i < 20) != (j < 20) else
            {
                return
            }
            if min(i, j) == 19 && max(i, j) == 20
            {
                row[28] = -1
            }
            else
            {
                row[28] = -3
                row[1] += 5
            }
        }
        let result = errors(PoseAveraging.solve(count: cameras.count, pairs), cameras)
        #expect(result.rotationErrors.max()! < 0.05 && result.positionErrors.max()! < 0.002, "\(result)")
    }
}
