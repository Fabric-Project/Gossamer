import Foundation
import Metal
import Testing
import simd
@testable import GossamerCore

@Suite struct OrbitTests {
    /// Cameras on a circle that all look at one point.
    private var circle: Reconstruction {
        let middle = SIMD3<Float>(1, 0.5, -2)
        return Reconstruction(shots: (0..<12).map { i in
            let angle = Float(i) * .pi / 6, position = middle + SIMD3(4 * sin(angle), -1, 4 * cos(angle)), ahead = simd_normalize(middle - position)
            let right = simd_normalize(simd_cross([0, 1, 0], ahead)), down = simd_cross(ahead, right)
            return .init(photo: i, camera: Camera(rotation: (right, down, ahead), translation: -SIMD3(simd_dot(right, position), simd_dot(down, position), simd_dot(ahead, position)),
                                                  focal: [800, 800], center: [500, 400], width: 1000, height: 800), distortion: Distortion())
        }, points: [], leftOut: [], medianError: 0)
    }

    @Test func startsAtAPhotoAndTurnsAroundTheSubject() {
        var orbit = Orbit(circle)
        let photo = circle.shots[6].camera, start = orbit.camera(width: 1000, height: 800)
        #expect(simd_distance(start.position, photo.position) < 1e-3 && simd_distance(start.rotation.0, photo.rotation.0) < 1e-3 && simd_distance(start.focal, photo.focal) < 1e-2)
        #expect(simd_distance(orbit.target, [1, 0.5, -2]) < 0.05)
        orbit.turn(by: [0.4, -0.2])
        let turned = orbit.camera(width: 600, height: 400)
        #expect(abs(simd_distance(turned.position, orbit.target) - orbit.distance) < 1e-3)
        #expect(simd_distance(turned.project(orbit.target)!, [300, 200]) < 0.1, "the target stays in the middle")
        #expect(turned.rotation.1.y > 0, "up stays up")
        orbit.turn(by: [0, 50])
        #expect(orbit.camera(width: 10, height: 10).position.x.isFinite)
    }

    /// What faces the viewer must move the way it is dragged.
    @Test func turningFollowsThePointer() {
        for drag in [SIMD2<Float>(0.05, 0), [-0.05, 0], [0, 0.05], [0, -0.05]] {
            var orbit = Orbit(circle)
            let front = orbit.target + 0.3 * (orbit.camera(width: 800, height: 800).position - orbit.target), before = orbit.camera(width: 800, height: 800).project(front)!
            orbit.turn(by: drag)
            #expect(simd_dot(orbit.camera(width: 800, height: 800).project(front)! - before, drag) > 0.5)
        }
    }

    @Test func panningFollowsThePointer() {
        var orbit = Orbit(circle)
        let old = orbit.target
        orbit.pan(by: [0.25, -0.1], aspect: 1)
        #expect(simd_distance(orbit.camera(width: 800, height: 800).project(old)!, [600, 320]) < 0.5)
        var wide = Orbit(circle)
        wide.pan(by: [0.25, -0.1], aspect: 3)
        #expect(simd_distance(wide.camera(width: 2400, height: 800).project(old)!, [1400, 320]) < 0.5)
        let before = orbit.distance
        orbit.approach(by: 2)
        #expect(abs(orbit.distance - before / 2) < 1e-5)
    }
}

@Suite struct EstimateTests {
    @Test func longerTrainingTakesLonger() {
        var training = TrainingOptions()
        training.steps = 3000
        let normal = Estimate(photos: [], longestSide: 1000), long = Estimate(photos: [], longestSide: 1000, training: training)
        #expect(long.planned[2] == 3 * normal.planned[2] && long.planned[..<2] == normal.planned[..<2])
    }

    @Test func learnsFromTheTimeSpent() {
        var estimate = Estimate(photos: [], longestSide: 1000)
        let start = Date(), total = estimate.total
        #expect(abs(estimate.progress(.findingCameras, 0, now: start).remaining - total) < 0.01)
        // Twice as slow as planned
        let planned = estimate.planned[0]
        _ = estimate.progress(.findingCameras, 1, now: start + 2 * planned)
        let next = estimate.progress(.placingPhotos, 0, now: start + 2 * planned)
        #expect(next.remaining > (total - planned) * 1.2 && next.remaining < (total - planned) * 2.1)
        #expect(estimate.progress(.training, 0.5, now: start + 20).remaining >= 0)
    }
}

/// Real photos through the whole job, without any COLMAP files.
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded && Benchmark.hasModel)) struct SplatJobTests {
    static func photos(_ count: Int, every: Int) throws -> [PhotoInfo] {
        let all = PhotoInfo.collect([Benchmark.root.appending(path: "tandt_db/tandt/truck/images")]).photos
        #expect(all.count == 251)
        return (0..<count).map { all[$0 * every] }
    }

    @Test func collectsPhotosFromFoldersOnce() throws {
        let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck/images"), damaged = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).jpg")
        try Data([1, 2, 3]).write(to: damaged)
        defer { try? FileManager.default.removeItem(at: damaged) }
        let (photos, unreadable) = PhotoInfo.collect([folder, folder.appending(path: "000005.jpg"), damaged])
        #expect(photos.count == 251 && photos[0].url.lastPathComponent == "000001.jpg" && unreadable == [damaged.lastPathComponent])
    }

    @Test func stopsWhenAsked() throws {
        struct Stop: Error {}
        let job = try SplatJob(device: MTLCreateSystemDefaultDevice()!, photos: Self.photos(12, every: 2), model: Benchmark.model)
        var last = 0.0
        #expect(throws: Stop.self) {
            _ = try job.findCameras { p in
                last = p.fraction
                if p.step == .findingCameras && p.fraction > 0.3 { throw Stop() }
            }
        }
        #expect(last > 0.3 && last < 0.9)
    }

    /// Every fourth photo of Truck, so that its far side hardly shares points with the rest, and what looks alike from
    /// opposite sides would put photos on the wrong one.
    @Test func fewPhotosFindTheirCameras() throws {
        let photos = try Self.photos(60, every: 4), job = try SplatJob(device: MTLCreateSystemDefaultDevice()!, photos: photos, model: Benchmark.model)
        let found = try job.findCameras()
        #expect(found.unplaced.count <= 2, "\(found.unplaced.map { photos[$0].url.lastPathComponent })")
        let scene = try ColmapScene(folder: RefineTests.folder, images: "images", holdOut: false)
        let known = Dictionary(uniqueKeysWithValues: scene.train.map { ($0.url.lastPathComponent, $0.camera) })
        let comparison = PoseComparison(estimated: found.shots.map { aimed($0.camera) }, reference: found.shots.map { known[photos[$0.photo].url.lastPathComponent]! })
        #expect(comparison.rotationErrors.max()! < 0.5 && comparison.positionErrors.max()! < 0.02, "\(comparison)")
    }

    /// Also checks that looking at the splat while it trains works, and does not disturb the training.
    @Test func photosBecomeASplat() throws {
        let device = MTLCreateSystemDefaultDevice()!
        var settings = SplatSettings()
        (settings.longestSide, settings.holdsOut) = (500, true)
        let job = try SplatJob(device: device, photos: Self.photos(16, every: 2), model: Benchmark.model, settings: settings)
        var steps: [SplatStep] = []
        let found = try job.findCameras { p in
            #expect(p.fraction >= 0 && p.fraction <= 1 && p.remaining >= 0)
            if steps.last != p.step { steps.append(p.step) }
        }
        #expect(steps == [.findingCameras, .placingPhotos])
        try #require(found.shots.count == 16)
        #expect(job.heldOut(found) == [4, 12])
        let (trainer, held) = try job.makeTrainer(found, holdOut: [7])
        try #require(held.count == 1 && held[0].image.width == 500)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 320, height: 200, mipmapped: false)
        descriptor.usage = [.shaderWrite]
        descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)!, orbit = Orbit(found)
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
