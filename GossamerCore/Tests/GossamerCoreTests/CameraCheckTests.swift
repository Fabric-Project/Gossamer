import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite(.enabled(if: Benchmark.isDownloaded)) struct CameraCheckTests
{
    private struct Scene
    {
        let photos: PhotoSet
        let gpu: GPU
        var found: Reconstruction

        /// Every `step`th photo of Truck with COLMAP's cameras
        init(step: Int) throws
        {
            let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck")
            let all = PhotoInfo.collect([folder.appending(path: "images")]) { _ in }.photos
            let some = stride(from: 0, to: 24 * step, by: step).map { all[$0] }
            found = try KnownCameras.read(in: [folder])!.fit(some).reconstruction
            gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
            photos = PhotoSet(some, processor: try ImageProcessor(gpu: gpu))
        }

        func check(slanted: Bool = false) throws -> Reconstruction
        {
            try CameraCheck(gpu: gpu).run(found, slanted: slanted) { chosen in
                var images: [PixelImage] = []
                try photos.resized(chosen, longestSide: CameraCheck.size) { images += $0.map(\.image) }
                return images
            }
        }
    }

    @Test func rightCamerasFit() throws
    {
        let checked = try Scene(step: 2).check()
        #expect(checked.shots.allSatisfy { $0.fits == true } && !checked.needsCheck)
    }

    @Test func noticesABumpedCamera() throws
    {
        var scene = try Scene(step: 2)
        let bump = simd_quatf(angle: 0.04, axis: simd_normalize([1, 0.3, 0]))
        var camera = scene.found.shots[7].camera
        let old = (camera.rotation, camera.translation)
        let turn = simd_float3x3(bump)
        let rows = turn * simd_float3x3(rows: [old.0.0, old.0.1, old.0.2])
        let turned = rows.transpose
        camera.rotation = (turned[0], turned[1], turned[2])
        camera.translation = turn * old.1
        scene.found.shots[7].camera = camera
        let checked = try scene.check()
        #expect(checked.shots.indices.filter { checked.shots[$0].fits == false } == [7])
        #expect(checked.doubt(checked.shots[7]) == .misplaced)
    }

    @Test func refusesMixedUpNames() throws
    {
        var scene = try Scene(step: 2)
        let cameras = scene.found.shots.map(\.camera)
        for index in cameras.indices
        {
            scene.found.shots[index].camera = cameras[(index + 5) % cameras.count]
        }
        #expect(throws: GossamerError.self) { _ = try scene.check() }
    }

    /// Calibration of a rig often has no points.
    @Test func findsPointsIfThereAreNone() throws
    {
        var scene = try Scene(step: 2)
        let before = scene.found
        scene.found.points = []
        let checked = try scene.check()
        #expect(checked.points.count > 500 && checked.medianError < 1)
        // The scene stays where it was, but may get another size.
        let factor = Float(checked.origin!.scale / before.origin!.scale)
        #expect(0.4...2.5 ~= factor)
        #expect(simd_distance(checked.shots[3].camera.position, before.shots[3].camera.position * factor) < 1e-3)
    }
}
