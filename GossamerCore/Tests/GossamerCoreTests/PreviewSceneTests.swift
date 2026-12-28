import Metal
import Testing
import simd

@testable import GossamerCore

/// Truck's real cameras and points, as COLMAP found them.
@Suite(.enabled(if: Benchmark.isDownloaded)) struct PreviewSceneTests
{
    let scene: PreviewScene

    init() throws
    {
        let truck = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images", holdOut: false)
        scene = PreviewScene(
            shots: truck.train.enumerated().map { .init(photo: $0.offset, camera: $0.element.camera) }, points: truck.points)
    }

    private func pixels(_ texture: MTLTexture) -> [SIMD4<UInt8>]
    {
        var values = [SIMD4<UInt8>](repeating: .zero, count: texture.width * texture.height)
        texture.getBytes(
            &values, bytesPerRow: texture.width * 4, from: MTLRegionMake2D(0, 0, texture.width, texture.height), mipmapLevel: 0)
        return values
    }

    @Test func seesWhatThePhotoSaw()
    {
        let cameras = scene.shots.map(\.camera)
        for camera in cameras
        {
            let view = Orbit(at: camera, among: cameras).camera(width: camera.width, height: camera.height)
            #expect(simd_distance(view.position, camera.position) < 0.01)
            for (a, b) in [
                (view.rotation.0, camera.rotation.0), (view.rotation.1, camera.rotation.1), (view.rotation.2, camera.rotation.2)
            ]
            {
                #expect(simd_distance(a, b) < 0.002)
            }
            #expect(abs(view.focal.y / camera.focal.y - 1) < 0.001)
        }
        // A wide view shows the whole photo at the same height, a tall one at the same width.
        let c = cameras[7]
        let wide = Orbit(at: c, among: cameras).camera(width: c.width * 3, height: c.height)
        let tall = Orbit(at: c, among: cameras).camera(width: c.width, height: c.height * 3)
        #expect(abs(wide.focal.y / c.focal.y - 1) < 0.001 && abs(tall.focal.y / c.focal.y - 1) < 0.001)
    }

    @Test func fliesBetweenPhotos()
    {
        let cameras = scene.shots.map(\.camera)
        let a = Orbit(at: cameras[0], among: cameras)
        let b = Orbit(at: cameras[100], among: cameras)
        #expect(Orbit.between(a, b, 0) == a && Orbit.between(a, b, 1) == b)
        var last = a
        for i in 1...50
        { // No step may swing around the long way
            let next = Orbit.between(a, b, Float(i) / 50)
            let (p, q) = (last.camera(width: 100, height: 100), next.camera(width: 100, height: 100))
            #expect(simd_dot(p.rotation.2, q.rotation.2) > 0.99)
            last = next
        }
    }

    @Test func drawsCamerasThatCanBeClicked() throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        let renderer = try SceneRenderer(device: device)
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 1200, height: 800, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .shared
        let texture = device.makeTexture(descriptor: d)!
        let view = Orbit(over: scene.shots.map(\.camera))!.camera(width: 1200, height: 800)
        renderer.show(scene)
        try renderer.draw(view, to: texture, overlay: false) { $0 == 60 ? [1, 0, 0, 1] : nil }
        let shown = pixels(texture)
        #expect(shown.filter { $0.x > 40 && $0.y > 40 }.count > 20_000, "points")
        // Every camera is in view, and a click where it is drawn finds it.
        let red = shown.indices.filter { shown[$0].z == 255 && shown[$0].x < 10 && shown[$0].y < 10 }.map {
            SIMD2(Float($0 % 1200), Float($0 / 1200))
        }
        #expect(red.count > 20)
        let middle = red.reduce(.zero, +) / Float(max(red.count, 1))
        let found = scene.photo(at: middle, in: view, within: 12)
        #expect(found.map { abs($0 - 60) <= 1 } == true, "\(String(describing: found))")
        #expect(scene.photo(at: [2, 2], in: view, within: 12) == nil)
        let visible = scene.shots.filter { s in
            let p =
                SIMD3(
                    simd_dot(view.rotation.0, s.camera.position), simd_dot(view.rotation.1, s.camera.position),
                    simd_dot(view.rotation.2, s.camera.position)) + view.translation
            let at = view.focal * SIMD2(p.x, p.y) / p.z + view.center
            return p.z > 0 && at.x > 0 && at.y > 0 && at.x < 1200 && at.y < 800
        }
        #expect(visible.count == scene.shots.count)
        // Over a splat, only the cameras change.
        try renderer.draw(view, to: texture, overlay: true) { $0 == 60 ? [0, 1, 0, 1] : nil }
        let over = pixels(texture)
        #expect(zip(shown, over).filter { $0 != $1 }.count < red.count * 2 + 50)
    }
}
