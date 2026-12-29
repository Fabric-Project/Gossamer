import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite(.enabled(if: Benchmark.isDownloaded)) struct RoomDepthTests
{
    /// Three photos of Truck from known cameras, compared with COLMAP's points. Some of those are hidden behind the truck.
    @Test func depthMatchesKnownCameras() throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images")
        let network = try RoomDepth(device: device)
        let shots = Array(scene.train.prefix(3))
        let set = try PhotoSet(shots.map { try PhotoInfo($0.url) }, device: device)
        var views: [(picture: PixelImage, camera: Camera)] = []
        try set.process(
            [0, 1, 2],
            { i in
                let info = set.infos[i]
                let size = network.inputSize(width: info.width, height: info.height)
                return (.crop(origin: .zero, size: [Float(info.width), Float(info.height)]), size.width, size.height)
            }
        ) {
            for one in $0
            {
                views.append((one.image, shots[one.photo].camera.resized(width: one.image.width, height: one.image.height)))
            }
        }
        var maps = zip(views, try network.predict(views)).map { DepthMap(camera: $0.camera, values: $1) }
        let scale = DepthMap.fit(&maps, to: scene.points.map(\.position))
        #expect(scale > 0.7 && scale < 1.4, "\(scale)")
        for map in maps
        {
            let ratios = map.ratios(scene.points.map(\.position)).map(\.ratio)
            #expect(abs(try #require(DepthMap.commonRatio(ratios)) - 1) < 0.05)
        }
    }
}
