import Foundation
import Metal
import Testing
import simd
@testable import GossamerCore

/// True cameras of real photos, seen in pairs.
@Suite(.enabled(if: Benchmark.isDownloaded)) struct PoseAveragingTests {
    /// Pose of each camera relative to each other one, in the numbers the network gives. `change` may spoil some.
    private func relative(_ cameras: [Camera], confidence: Float = 5, _ change: (Int, Int, inout [Float]) -> Void = { _, _, _ in }) -> [Float] {
        cameras.indices.flatMap { i in cameras.indices.flatMap { j -> [Float] in
            func matrix(_ c: Camera) -> simd_float3x3 { simd_float3x3(rows: [c.rotation.0, c.rotation.1, c.rotation.2]) }
            let r = matrix(cameras[j]) * matrix(cameras[i]).transpose, t = cameras[j].translation - r * cameras[i].translation
            let q = simd_quatf(r)
            // The scale of a quaternion does not matter.
            var row = [t.x, t.y, t.z, 2 * q.imag.x, 2 * q.imag.y, 2 * q.imag.z, 2 * q.real] + [Float](repeating: 0.1, count: 21) + [confidence]
            if i != j { change(i, j, &row) }
            return row
        } }
    }

    private func cameras() throws -> [Camera] {
        try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false).train.prefix(40).map(\.camera)
    }

    private func errors(_ poses: [PoseAveraging.Pose], _ cameras: [Camera]) -> PoseComparison {
        let found = zip(poses, cameras).map { p, c in
            let r = simd_double3x3(p.rotation).transpose
            return Camera(rotation: (SIMD3<Float>(r[0]), SIMD3<Float>(r[1]), SIMD3<Float>(r[2])), translation: SIMD3<Float>(p.translation), focal: c.focal, center: c.center, width: c.width, height: c.height)
        }
        return PoseComparison(estimated: found, reference: cameras)
    }

    @Test func agreeingPairsGiveBackTheCameras() throws {
        let cameras = try cameras(), poses = PoseAveraging.solve(count: cameras.count, relative(cameras))
        #expect(simd_length(poses[0].translation) == 0 && abs(poses[0].rotation.real) > 0.999999, "the first camera is the origin")
        let result = errors(poses, cameras)
        #expect(result.rotationErrors.max()! < 0.05 && result.positionErrors.max()! < 0.002, "\(result)")
    }

    @Test func pairsWithoutConfidenceDoNotCount() throws {
        let cameras = try cameras()
        let pairs = relative(cameras) { i, j, row in
            guard abs(i - j) > 12 else { return }
            row[0] += 3; row[3] = -row[4]; row[28] = -4
        }
        let result = errors(PoseAveraging.solve(count: cameras.count, pairs), cameras)
        #expect(result.rotationErrors.max()! < 0.05 && result.positionErrors.max()! < 0.002, "\(result)")
    }

    /// Two halves that only doubtful pairs connect stay together by the best of those.
    @Test func doubtfulPairsConnectWhatNothingElseDoes() throws {
        let cameras = try cameras()
        let pairs = relative(cameras) { i, j, row in
            guard (i < 20) != (j < 20) else { return }
            if min(i, j) == 19 && max(i, j) == 20 { row[28] = -1 } else { row[28] = -3; row[1] += 5 }
        }
        let result = errors(PoseAveraging.solve(count: cameras.count, pairs), cameras)
        #expect(result.rotationErrors.max()! < 0.05 && result.positionErrors.max()! < 0.002, "\(result)")
    }
}

/// Runs the real network on real photos.
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded && Benchmark.hasModel)) struct VGGTMuTests {
    @Test func camerasOfTruckPhotosMatchColmap() throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let views = stride(from: 0, to: scene.train.count, by: 10).map { scene.train[$0] }
        let network = try VGGTMu(device: MTLCreateSystemDefaultDevice()!, weights: Benchmark.model)
        let size = network.inputSize(width: 979, height: 546)
        #expect(size == (256, 144) && network.inputSize(width: 3024, height: 4032) == (192, 256))
        let photos = try PhotoSet(views.map { try PhotoInfo($0.url) }, device: MTLCreateSystemDefaultDevice()!)
        var images: [PixelImage] = []
        try photos.process(Array(views.indices), { _ in (.crop(origin: .zero, size: [979, 546]), size.width, size.height) }) { images += $0.map(\.image) }
        let (predictions, embeddings) = try network.predict(images)
        let cameras = predictions.map { p in
            var c = p.camera
            (c.focal, c.center, c.width, c.height) = (c.focal * SIMD2(979 / Float(size.width), 546 / Float(size.height)), [489.5, 273], 979, 546)
            return c
        }
        let result = PoseComparison(estimated: cameras, reference: views.map(\.camera))
        #expect(embeddings.count == views.count && embeddings[0].count == 768)
        #expect(result.rotationErrors.max()! < 5, "\(result)")
        #expect(result.auc30 > 0.85, "\(result)")
        #expect(abs(result.focalRatio - 1) < 0.1, "\(result)")
    }

    /// Truck was photographed in a circle, so file order says which photos look alike.
    @Test func embeddingsAreClosestForNeighboringPhotos() throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let network = try VGGTMu(device: MTLCreateSystemDefaultDevice()!, weights: Benchmark.model), size = network.inputSize(width: 979, height: 546)
        let photos = try PhotoSet([0, 1, 60, 61, 110, 111].map { try PhotoInfo(scene.train[$0].url) }, device: MTLCreateSystemDefaultDevice()!)
        var images: [PixelImage] = []
        try photos.process(Array(0..<6), { _ in (.crop(origin: .zero, size: [979, 546]), size.width, size.height) }) { images += $0.map(\.image) }
        let result = try network.predict(images, chosen: [0, 2])
        #expect(result.predictions.count == 2 && result.embeddings.count == 6)
        #expect(CameraRefiner.similar(result.embeddings, neighbors: 1).map { [$0.0, $0.1] } == [[0, 1], [2, 3], [4, 5]])
    }
}
