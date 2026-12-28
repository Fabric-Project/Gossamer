import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// Runs the real network on real photos.
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded && Benchmark.hasModel)) struct VGGTMuTests
{
    @Test func camerasOfTruckPhotosMatchColmap() throws
    {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let views = stride(from: 0, to: scene.train.count, by: 10).map { scene.train[$0] }
        let network = try VGGTMu(device: MTLCreateSystemDefaultDevice()!, weights: Benchmark.model)
        let size = network.inputSize(width: 979, height: 546)
        #expect(size == (256, 144) && network.inputSize(width: 3024, height: 4032) == (192, 256))
        let photos = try PhotoSet(views.map { try PhotoInfo($0.url) }, device: MTLCreateSystemDefaultDevice()!)
        var images: [PixelImage] = []
        try photos.process(Array(views.indices), { _ in (.crop(origin: .zero, size: [979, 546]), size.width, size.height) }) {
            images += $0.map(\.image)
        }
        let (predictions, embeddings) = try network.predict(images)
        let cameras = predictions.map { p in
            var c = p.camera
            c.focal = c.focal * SIMD2(979 / Float(size.width), 546 / Float(size.height))
            c.center = [489.5, 273]
            c.width = 979
            c.height = 546
            return c
        }
        let result = PoseComparison(estimated: cameras, reference: views.map(\.camera))
        #expect(embeddings.count == views.count && embeddings[0].count == 768)
        #expect(result.rotationErrors.max()! < 5, "\(result)")
        #expect(result.auc30 > 0.85, "\(result)")
        #expect(abs(result.focalRatio - 1) < 0.1, "\(result)")
    }

    /// Truck was photographed in a circle, so file order says which photos look alike.
    @Test func embeddingsAreClosestForNeighboringPhotos() throws
    {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        let network = try VGGTMu(device: MTLCreateSystemDefaultDevice()!, weights: Benchmark.model)
        let size = network.inputSize(width: 979, height: 546)
        let photos = try PhotoSet(
            [0, 1, 60, 61, 110, 111].map { try PhotoInfo(scene.train[$0].url) }, device: MTLCreateSystemDefaultDevice()!)
        var images: [PixelImage] = []
        try photos.process(Array(0..<6), { _ in (.crop(origin: .zero, size: [979, 546]), size.width, size.height) }) {
            images += $0.map(\.image)
        }
        let result = try network.predict(images, chosen: [0, 2])
        #expect(result.predictions.count == 2 && result.embeddings.count == 6)
        #expect(CameraRefiner.similar(result.embeddings, neighbors: 1).map { [$0.0, $0.1] } == [[0, 1], [2, 3], [4, 5]])
    }
}
