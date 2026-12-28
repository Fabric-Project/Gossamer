import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// Real photos through the whole job, without any COLMAP files.
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded && Benchmark.hasModel)) struct SplatJobTests
{
    static func photos(_ count: Int, every: Int) throws -> [PhotoInfo]
    {
        let all = PhotoInfo.collect([Benchmark.root.appending(path: "tandt_db/tandt/truck/images")]).photos
        #expect(all.count == 251)
        return (0..<count).map { all[$0 * every] }
    }

    @Test func collectsPhotosFromFoldersOnce() throws
    {
        let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck/images")
        let damaged = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).jpg")
        try Data([1, 2, 3]).write(to: damaged)
        defer { try? FileManager.default.removeItem(at: damaged) }
        let (photos, unreadable) = PhotoInfo.collect([folder, folder.appending(path: "000005.jpg"), damaged])
        #expect(photos.count == 251 && photos[0].url.lastPathComponent == "000001.jpg" && unreadable == [damaged.lastPathComponent])
    }

    @Test func stopsWhenAsked() throws
    {
        struct Stop: Error {}
        let job = try SplatJob(device: MTLCreateSystemDefaultDevice()!, photos: Self.photos(12, every: 2), model: Benchmark.model)
        var last = 0.0
        #expect(throws: Stop.self) {
            _ = try job.findCameras { p in
                last = p.fraction
                if p.step == .findingCameras && p.fraction > 0.3
                {
                    throw Stop()
                }
            }
        }
        #expect(last > 0.3 && last < 0.9)
    }

    /// Every fourth photo of Truck, so that its far side hardly shares points with the rest, and what looks alike from
    /// opposite sides would put photos on the wrong one.
    @Test func fewPhotosFindTheirCameras() throws
    {
        let photos = try Self.photos(60, every: 4)
        let job = try SplatJob(device: MTLCreateSystemDefaultDevice()!, photos: photos, model: Benchmark.model)
        let found = try job.findCameras()
        #expect(found.unplaced.count <= 2, "\(found.unplaced.map { photos[$0].url.lastPathComponent })")
        let scene = try ColmapScene(folder: RefineTests.folder, images: "images", holdOut: false)
        let known = Dictionary(uniqueKeysWithValues: scene.train.map { ($0.url.lastPathComponent, $0.camera) })
        let comparison = PoseComparison(
            estimated: found.shots.map { aimed($0.camera) }, reference: found.shots.map { known[photos[$0.photo].url.lastPathComponent]! })
        #expect(comparison.rotationErrors.max()! < 0.5 && comparison.positionErrors.max()! < 0.02, "\(comparison)")
    }

    /// Also checks that looking at the splat while it trains works, and does not disturb the training.
    @Test func photosBecomeASplat() throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        var settings = SplatSettings()
        settings.longestSide = 500
        settings.holdsOut = true
        let job = try SplatJob(device: device, photos: Self.photos(16, every: 2), model: Benchmark.model, settings: settings)
        var steps: [SplatStep] = []
        let found = try job.findCameras { p in
            #expect(p.fraction >= 0 && p.fraction <= 1 && p.remaining >= 0)
            if steps.last != p.step
            {
                steps.append(p.step)
            }
        }
        #expect(steps == [.findingCameras, .placingPhotos])
        try #require(found.shots.count == 16)
        #expect(job.heldOut(found) == [4, 12])
        let (trainer, held) = try job.makeTrainer(found, holdOut: [7])
        try #require(held.count == 1 && held[0].image.width == 500)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 320, height: 200, mipmapped: false)
        descriptor.usage = [.shaderWrite]
        descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)!
        let orbit = Orbit(found)
        try job.train(trainer) { _, p in if p.iteration % 50 == 0 { try trainer.draw(orbit.camera(width: 320, height: 200), to: texture) } }
        var pixels = [UInt8](repeating: 0, count: 320 * 200 * 4)
        texture.getBytes(&pixels, bytesPerRow: 320 * 4, from: MTLRegionMake2D(0, 0, 320, 200), mipmapLevel: 0)
        let mean = pixels.reduce(0) { $0 + Double($1) } / Double(pixels.count)
        #expect(mean > 90 && mean < 230, "the preview shows something: \(mean)") // Alpha alone gives 64
        let quality = ImageQuality(try trainer.render(held[0].camera), held[0].image.photo)
        #expect(quality.psnr > 19, "\(quality)")
        #expect(abs(try trainer.psnr(held[0].image.pixels, held[0].camera, trainer.cameras?.look) - quality.psnr) < 0.001)
        let heldMatch = try #require(try trainer.photoMatch(held))
        #expect(try heldMatch > 19 && trainer.photoMatch() > heldMatch, "photos it learned from match better than \(heldMatch) dB")
        #expect(try trainer.photoMatch([]) == nil)
    }
}
