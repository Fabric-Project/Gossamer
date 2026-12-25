import Foundation
import Metal
import Testing
import simd
@testable import GossamerCore

@Suite struct ResizeTests {
    /// Values from Pillow's documented algorithm: a = -0.5, and the kernel stretched by the scale when shrinking.
    @Test func bicubicWeights() {
        let same = BicubicFilter(from: 7, to: 7).taps
        #expect(same.enumerated().allSatisfy { i, tap in tap.weights.enumerated().allSatisfy { abs($1 - (tap.first + $0 == i ? 1 : 0)) < 1e-6 } })
        // Doubling: output 7 falls at 3.75, 1/4 of a pixel past the center of source pixel 3.
        let double = BicubicFilter(from: 8, to: 16).taps[7]
        #expect(double.first == 1 || double.first == 2)
        let weights = double.weights.filter { abs($0) > 1e-6 }
        #expect(zip(weights, [-0.0703125, 0.8671875, 0.2265625, -0.0234375] as [Float]).allSatisfy { abs($0 - $1) < 1e-5 })
        #expect(BicubicFilter(from: 100, to: 25).taps[10].weights.count == 16)
    }
}

/// Runs the real network on real photos, so it needs the weights and a few seconds of GPU time.
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded && Benchmark.hasVGGT)) struct VGGTTests {
    @Test func camerasOfFiveTruckPhotosMatchColmap() throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let views = [0, 12, 24, 36, 48].map { scene.train[$0] }
        let vggt = try VGGT(device: MTLCreateSystemDefaultDevice()!, weights: Benchmark.vggt, width: 518)
        let predictions = try vggt.predict(Self.images(views.map(\.url), vggt)).predictions
        // From the network's image size to the photos'
        let cameras = predictions.map { $0.camera.resized(width: 979, height: 546) }
        #expect(simd_length(cameras[0].position) < 0.05, "the first photo is the origin")
        let result = PoseComparison(estimated: cameras, reference: views.map(\.camera))
        #expect(result.rotationErrors.max()! < 3, "\(result)")
        #expect(result.auc30 > 0.85, "\(result)")
        #expect(abs(result.focalRatio - 1) < 0.1, "\(result)")
    }

    private static func images(_ urls: [URL], _ vggt: VGGT) throws -> [PixelImage] {
        let photos = try PhotoSet(urls.map { try PhotoInfo($0) }, device: MTLCreateSystemDefaultDevice()!), size = vggt.inputSize(width: 979, height: 546)
        var images: [PixelImage] = []
        try photos.process(Array(urls.indices), { _ in (.crop(origin: .zero, size: [979, 546]), size.width, size.height) }) { images += $0.map(\.image) }
        return images
    }

    @Test func packedModelGivesTheSameCameras() throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let packed = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: packed) }
        try VGGT.pack(Benchmark.vggt, to: packed)
        let results = try [Benchmark.vggt, packed].map { url -> [Camera] in
            let vggt = try VGGT(device: MTLCreateSystemDefaultDevice()!, weights: url)
            return try vggt.predict(Self.images([0, 12, 24, 36].map { scene.train[$0].url }, vggt)).predictions.map(\.camera)
        }
        let difference = PoseComparison(estimated: results[1], reference: results[0])
        #expect(difference.rotationErrors.max()! < 0.1 && difference.positionErrors.max()! < 0.01, "\(difference)")
    }

    /// Truck was photographed in a circle, so file order says which photos look alike.
    @Test func embeddingsAreClosestForNeighboringPhotos() throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let vggt = try VGGT(device: MTLCreateSystemDefaultDevice()!, weights: Benchmark.vggt)
        let result = try vggt.predict(Self.images([0, 1, 60, 61, 110, 111].map { scene.train[$0].url }, vggt), chosen: [0, 2])
        #expect(result.predictions.count == 2 && result.embeddings.count == 6)
        #expect(CameraRefiner.similar(result.embeddings, neighbors: 1).map { [$0.0, $0.1] } == [[0, 1], [2, 3], [4, 5]])
    }
}
