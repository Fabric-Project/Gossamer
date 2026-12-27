import CoreImage
import CoreMedia
import Foundation
import Metal
import Testing
import simd
@testable import GossamerCapture
@testable import GossamerCore

@Suite struct LidarTests {
    private let camera = Camera(rotation: ([1, 0, 0], [0, 1, 0], [0, 0, 1]), translation: .zero, focal: [1500, 1500], center: [960, 540], width: 1920, height: 1080)
    private func picture(_ meters: (Int, Int) -> Float) -> DepthPicture {
        DepthPicture(time: .zero, width: 320, height: 180, meters: (0..<320 * 180).map { meters($0 % 320, $0 / 320) })
    }

    @Test func leavesOutEdgesAndWhatIsFar() throws {
        let map = try #require(Lidar.map(picture { x, _ in x < 100 ? 1 : x < 200 ? 2 : 6 }, .init(photo: 0, camera: camera, distortion: Distortion()), ideal: camera))
        let row = (0..<320).map { map.values[90 * 320 + $0] }
        #expect(row[1..<99].allSatisfy { $0 == 1 } && row[101..<199].allSatisfy { $0 == 2 } && [0, 99, 100, 199, 200, 300].allSatisfy { row[$0] == .infinity })
        // A picture of another shape shows something else.
        #expect(Lidar.map(DepthPicture(time: .zero, width: 320, height: 240, meters: .init(repeating: 1, count: 320 * 240)), .init(photo: 0, camera: camera, distortion: Distortion()), ideal: camera) == nil)
    }

    @Test func mostFramesAreWide() {
        #expect(Movie.split(80, [.wide, .telephoto]) == [60, 20] && Movie.split(81, [.wide, .telephoto]) == [61, 20] && Movie.split(2, [.wide, .telephoto]) == [2, 0])
        #expect(Movie.split(9, [.telephoto]) == [9] && Movie.split(80, [.wide, .ultraWide]) == [40, 40])
    }

    /// The parts of a map that points are in front of are wrong. Points behind it are hidden.
    @Test func leavesOutWhatIsBehindPoints() throws {
        var random = SeededRandom(state: 2)
        func points(_ z: Float, _ x: ClosedRange<Float>) -> [SIMD3<Float>] { (0..<200).map { _ in SIMD3(.random(in: x, using: &random) * z, .random(in: -0.35...0.35, using: &random) * z, z) } }
        let small = camera.resized(width: 320, height: 180), map = DepthMap(camera: small, values: .init(repeating: 2, count: 320 * 180))
        // On the left LiDAR is right, on the right it is too far. More is hidden behind it on the left.
        let lidar = try #require(try Lidar([0: map], points: points(2, -0.6 ... -0.05) + points(2, -0.6 ... -0.05) + points(1, 0.1...0.6) + points(4, -0.6 ... -0.05))), row = lidar.maps[0]!.values[(90 * 320)..<(91 * 320)]
        #expect(row.prefix(110).allSatisfy { abs($0 - 2) < 0.05 } && row.suffix(110).allSatisfy { $0 == .infinity })
    }

    /// Straight lines bend in the video as in the depth, but not in the map.
    @Test func undoesTheLens() throws {
        let bend = Distortion(k1: -0.1), ideal = bend.corrected(camera)
        /// A wall that is nearer on the right, as the bent picture shows it
        func wall(_ ray: SIMD2<Float>) -> Float { 2 / (1 + 0.5 * ray.x) }
        let map = try #require(Lidar.map(picture { x, y in wall(bend.undo((SIMD2(Float(x) + 0.5, Float(y) + 0.5) * 6 - camera.center) / camera.focal)) },
                                         .init(photo: 0, camera: camera, distortion: bend), ideal: ideal))
        for (x, y) in [(10, 10), (300, 170), (160, 90), (40, 150)] {
            let ray = (SIMD2(Float(x) + 0.5, Float(y) + 0.5) - map.camera.center) / map.camera.focal
            #expect(abs(map.values[y * 320 + x] / wall(ray) - 1) < 0.003)
        }
    }

    @Test func leavesOutMapsThatContradictTheOthers() throws {
        var random = SeededRandom(state: 1)
        let points = (0..<400).map { _ in SIMD3<Float>(.random(in: -1...1, using: &random), .random(in: -0.5...0.5, using: &random), 5) }
        let small = camera.resized(width: 320, height: 180)
        func map(_ z: Float) -> DepthMap { DepthMap(camera: small, values: .init(repeating: z, count: 320 * 180)) }
        let lidar = try #require(try Lidar([0: map(2), 1: map(2.02), 2: map(3), 3: map(1.99)], points: points))
        #expect(abs(lidar.scale - 2.5) < 0.05 && lidar.maps.keys.sorted() == [0, 1, 3] && lidar.contradicting == 1 && abs(lidar.maps[0]!.values[500] - 5) < 0.1)
        #expect(try Lidar([0: map(2)], points: []) == nil)
    }

    @Test func thinsPointsToTheLimit() throws {
        let small = camera.resized(width: 320, height: 180), device = MTLCreateSystemDefaultDevice()!
        let points = (0..<400).map { SIMD3<Float>(Float($0 % 20) / 10 - 1, Float($0 / 20) / 20 - 0.5, 5) }
        let lidar = try #require(try Lidar([0: DepthMap(camera: small, values: .init(repeating: 2, count: 320 * 180))], points: points))
        let picture = PixelImage(pixels: device.makeBuffer(length: 640 * 360 * 4)!, width: 640, height: 360)
        #expect(lidar.points([0: picture], limit: 1000).count <= 1000 && lidar.points([0: picture], limit: 1000).count > 400)
        #expect(lidar.points([0: picture], limit: 1_000_000).allSatisfy { abs($0.position.z - 5) < 0.1 })
    }

    /// In 20 pictures of a room, somebody walks by.
    @Test func whoeverMovesIsNotStill() throws {
        let still = try #require(Lidar.still((0..<20).map { k in picture { x, _ in x / 40 == k % 8 ? 1 : x == 319 && k > 3 ? .infinity : 3 } }))
        #expect(still.meters.enumerated().allSatisfy { i, z in i % 320 == 319 ? z == .infinity : z == 3 })
    }

    /// The network sees a box 10% too close, in front of a wall 5% too far away. LiDAR saw the left half of both, and the picture's lower half doesn't count.
    @Test func groundsDepthOnWhatWasMeasured() {
        let camera = camera.resized(width: 640, height: 360), small = camera.resized(width: 320, height: 180)
        func isBox(_ x: Int, _ y: Int) -> Bool { (200..<440).contains(x) && (60..<300).contains(y) }
        var map = DepthMap(camera: camera, values: (0..<640 * 360).map { isBox($0 % 640, $0 / 640) ? 1.8 : 4.2 })
        map.ground(on: DepthMap(camera: small, values: (0..<320 * 180).map { $0 % 320 < 160 ? isBox($0 % 320 * 2, $0 / 320 * 2) ? 2 : 4 : .infinity })) { $0.y < 0.5 }
        func at(_ x: Int, _ y: Int) -> Float { map.values[y * 640 + x] }
        // Both sides of the edge, and what lies close to what was measured
        #expect(abs(at(199, 100) - 4) < 0.03 && abs(at(200, 100) - 2) < 0.03 && abs(at(340, 100) - 2) < 0.03)
        // Too far from it, and what doesn't count
        #expect(abs(at(630, 100) - 4.2) < 0.01 && at(210, 200) == 1.8)
    }
}

enum Truck {
    static let root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["GOSSAMER_DATA"] ?? URL(fileURLWithPath: #filePath).appending(path: "../../../../../Data").standardized.path)
    static let photos = root.appending(path: "tandt_db/tandt/truck/images"), model = URL(fileURLWithPath: #filePath).appending(path: "../../../../Model/vggt-mu-half.safetensors").standardized
    static var isPossible: Bool { FileManager.default.fileExists(atPath: photos.path) && ((try? FileManager.default.attributesOfItem(atPath: model.path)[.size] as? Int) ?? 0) > 1_000_000 }
}

/// Real photos of Truck as a take of two cameras and LiDAR. The second camera is the middle of the first, and depth comes from a splat of all photos. So this shows
/// that the way from file to training works, but not how much real LiDAR helps.
@Suite(.serialized, .enabled(if: Truck.isPossible)) struct TakeOfTruck {
    static let size = (width: 960, height: 540), depthSize = (width: 320, height: 180)

    static func surface(_ width: Int, _ height: Int, _ format: OSType) -> CVPixelBuffer {
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, format, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
        return made!
    }

    /// What `trainer` has in front of a camera, in its units. Infinite where it is transparent.
    static func depth(_ trainer: Trainer, _ camera: Camera) throws -> [Float] {
        var settings = RenderSettings()
        (settings.background, settings.nearness) = (.zero, 5)
        let image = try trainer.rasterizer.render(trainer.state.model, camera: camera, degree: 0, settings: settings).1.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return (0..<camera.width * camera.height).map { let there = 1 - image[$0].w; return there > 0.9 ? 5 * there / image[$0].x : .infinity }
    }

    @Test func lidarAndBothCamerasReachTraining() async throws {
        let device = MTLCreateSystemDefaultDevice()!, all = PhotoInfo.collect([Truck.photos]).photos, infos = (0..<100).map { all[$0 * 2] }
        var settings = SplatSettings()
        settings.longestSide = 640
        let first = try SplatJob(device: device, photos: infos, model: Truck.model, settings: settings), truth = try first.findCameras()
        try #require(truth.shots.count == 100)
        let teacher = try first.makeTrainer(truth).trainer
        try first.train(teacher)

        // The take. 1 unit is 0.4 m.
        let metersPerUnit: Float = 0.4, url = FileManager.default.temporaryDirectory.appending(path: "truck-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        let context = CIContext(), (w, h) = Self.size
        var random = SeededRandom(state: 3)
        let frames = try truth.shots.map { shot -> (wide: CVPixelBuffer, tele: CVPixelBuffer, depth: CVPixelBuffer) in
            let image = CIImage(contentsOf: infos[shot.photo].url)!, scale = CGAffineTransform(scaleX: Double(w) / image.extent.width, y: Double(h) / image.extent.height)
            let wide = Self.surface(w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange), tele = Self.surface(w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
            context.render(image.transformed(by: scale), to: wide)
            context.render(image.transformed(by: scale.concatenating(CGAffineTransform(scaleX: 1.8, y: 1.8)).concatenating(CGAffineTransform(translationX: -0.4 * Double(w), y: -0.4 * Double(h)))), to: tele)
            // As the bent picture shows it: what the video shows at a pixel is somewhere else without distortion.
            let ideal = shot.distortion.corrected(shot.camera).resized(width: Self.depthSize.width, height: Self.depthSize.height), values = try Self.depth(teacher, ideal)
            let own = shot.camera.resized(width: ideal.width, height: ideal.height), depth = Self.surface(ideal.width, ideal.height, kCVPixelFormatType_DepthFloat16)
            CVPixelBufferLockBaseAddress(depth, [])
            for y in 0..<ideal.height {
                let row = (CVPixelBufferGetBaseAddress(depth)! + y * CVPixelBufferGetBytesPerRow(depth)).assumingMemoryBound(to: Float16.self)
                for x in 0..<ideal.width {
                    let at = shot.distortion.undo((SIMD2(Float(x) + 0.5, Float(y) + 0.5) - own.center) / own.focal) * ideal.focal + ideal.center
                    let z = at.x >= 0 && at.y >= 0 && at.x < Float(ideal.width) && at.y < Float(ideal.height) ? values[Int(at.y) * ideal.width + Int(at.x)] : .infinity
                    row[x] = z.isFinite ? Float16(z * metersPerUnit * .random(in: 0.99...1.01, using: &random)) : .nan
                }
            }
            CVPixelBufferUnlockBaseAddress(depth, [])
            return (wide, tele, depth)
        }
        let start = hostNanoseconds() + 500_000_000, step: Int64 = 100_000_000
        let info = CaptureInfo(take: UUID(), phone: UUID(), phoneName: "Truck", model: "iPhone", isMain: true, start: start, clockError: 0, date: Date(), lenses: [
            .init(name: .wide, width: w, height: h), .init(name: .telephoto, width: w, height: h)])
        let writer = try CaptureWriter(.init(url: url, info: info, frameRate: 10, depth: CMVideoDimensions(width: 320, height: 180), hasSound: false, clock: CMClockGetHostTimeClock(), start: start))
        writer.end(at: start + Int64(frames.count) * step)
        for k in 0...frames.count {
            let at = start + Int64(k) * step, time = CMTime(value: at, timescale: 1_000_000_000), frame = frames[min(k, frames.count - 1)]
            while hostNanoseconds() < at { try await Task.sleep(for: .milliseconds(2)) }
            writer.addVideo(CaptureWriterTests.sample(frame.wide, time), lens: 0)
            writer.addVideo(CaptureWriterTests.sample(frame.tele, time), lens: 1)
            writer.addDepth(frame.depth, at: time)
        }
        let failure = await withCheckedContinuation { next in writer.finish { next.resume(returning: $0) } }
        try #require(failure == nil && writer.dropped == 0, "\(String(describing: failure)), \(writer.dropped) dropped")

        // Frames of both cameras, each with a lens of its own
        let taken = try Movie.photos(url, count: 160) { _ in }, second = taken.filter { $0.track != nil }
        #expect(taken.count >= 120 && (30...50).contains(second.count) && Set(PhotoInfo.lenses(taken)).count == 2 && Set(taken.map(\.id)).count == taken.count, "\(taken.count), \(second.count)")
        let job = try SplatJob(device: device, photos: taken, model: Truck.model, settings: settings), found = try job.findCameras()
        if let keep = ProcessInfo.processInfo.environment["KEEP_TAKE"] { try? FileManager.default.copyItem(at: url, to: URL(fileURLWithPath: keep)) }
        #expect(found.shots.count >= taken.count - 4)
        let focal = { (isSecond: Bool) in PoseComparison.median(found.shots.filter { (taken[$0.photo].track != nil) == isSecond }.map { $0.camera.focal.x }) }
        #expect(abs(focal(true) / focal(false) / 1.8 - 1) < 0.02, "\(focal(true)) \(focal(false))")

        // Meters come out right: how far cameras are from each other says how large the new units are.
        let ideal = Dictionary(uniqueKeysWithValues: found.shots.map { ($0.photo, $0.distortion.corrected($0.camera)) }), lidar = try #require(try Lidar(taken, found, ideal: ideal))
        let wide = found.shots.filter { taken[$0.photo].track == nil }, places = wide.map { shot in truth.shots[min(Int((taken[shot.photo].time!.seconds * 10).rounded()), 99)].camera.position }
        var ratios: [Float] = []
        for i in wide.indices { for j in 0..<i where simd_distance(places[i], places[j]) > 1 { ratios.append(simd_distance(wide[i].camera.position, wide[j].camera.position) / (simd_distance(places[i], places[j]) * metersPerUnit)) } }
        print("units per meter: \(lidar.scale) by LiDAR, \(PoseComparison.median(ratios)) by cameras; \(lidar.maps.count) of \(wide.count) maps, \(lidar.contradicting) left out")
        #expect(abs(lidar.scale / PoseComparison.median(ratios) - 1) < 0.02 && lidar.contradicting <= 2 && lidar.maps.keys.allSatisfy { taken[$0].track == nil })

        // Training from every fourth moment of the first camera shows what depth is good for.
        let few = Set(wide.enumerated().filter { $0.offset % 4 == 0 }.map(\.element.photo)), others = Set(found.shots.map(\.photo)).subtracting(few)
        var results: [Bool: (psnr: Double, off: Float)] = [:]
        for seed in 0..<(ProcessInfo.processInfo.environment["SEEDS"].flatMap(UInt64.init) ?? 1) { for usesLidar in [false, true] {
            (settings.usesLidar, settings.training.seed) = (usesLidar, seed)
            let again = try SplatJob(device: device, photos: taken, model: Truck.model, settings: settings), (trainer, held) = try again.makeTrainer(found, holdOut: others)
            #expect(again.log.contains { $0.hasPrefix("LiDAR") } == usesLidar)
            again.log.filter { $0.hasPrefix("LiDAR") }.forEach { print($0) }
            try again.train(trainer)
            let quality = try held.filter { $0.lens == held.map(\.lens).min() }.map { ImageQuality(try trainer.render($0), $0.image.photo).psnr }
            var off: [Float] = []
            for (i, map) in lidar.maps where !few.contains(i) { off += zip(try Self.depth(trainer, map.camera), map.values).compactMap { $1.isFinite ? abs($0 / $1 - 1) : nil } }
            results[usesLidar] = (quality.reduce(0, +) / Double(quality.count), PoseComparison.median(off))
            print("\(few.count) photos, LiDAR \(usesLidar ? "on" : "off"): held-out photos \(results[usesLidar]!.psnr) dB, depth off by \(results[usesLidar]!.off * 100)%, \(trainer.splatCount) splats")
        } }
        #expect(results[true]!.off < results[false]!.off && results[true]!.psnr > results[false]!.psnr - 0.2)
    }
}
