import CoreImage
import CoreMedia
import Foundation
import Metal
import Testing
import simd

@testable import GossamerCapture
@testable import GossamerCore

/// Real photos of Truck as a take of two cameras and LiDAR. The second camera is the middle of the first, and depth comes from a splat of all photos. So this shows
/// that the way from file to training works, but not how much real LiDAR helps.
@Suite(.serialized, .enabled(if: Truck.isPossible)) struct TakeOfTruck
{
    static let size = (width: 960, height: 540), depthSize = (width: 320, height: 180)

    static func surface(_ width: Int, _ height: Int, _ format: OSType) -> CVPixelBuffer
    {
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, format, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
        return made!
    }

    /// What `trainer` has in front of a camera, in its units. Infinite where it is transparent.
    static func depth(_ trainer: Trainer, _ camera: Camera) throws -> [Float]
    {
        var settings = RenderSettings()
        settings.background = .zero
        settings.nearness = 5
        let image = try trainer.rasterizer.render(trainer.state.model, camera: camera, degree: 0, settings: settings).1.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        return (0..<camera.width * camera.height).map {
            let there = 1 - image[$0].w
            return there > 0.9 ? 5 * there / image[$0].x : .infinity
        }
    }

    @Test func lidarAndBothCamerasReachTraining() async throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        let all = PhotoInfo.collect([Truck.photos]).photos
        let infos = (0..<100).map { all[$0 * 2] }
        var settings = SplatSettings()
        settings.longestSide = 640
        let first = try SplatJob(device: device, photos: infos, model: Truck.model, settings: settings)
        let truth = try first.findCameras()
        try #require(truth.shots.count == 100)
        let teacher = try first.makeTrainer(truth).trainer
        try first.train(teacher)

        // The take. 1 unit is 0.4 m.
        let metersPerUnit: Float = 0.4
        let url = FileManager.default.temporaryDirectory.appending(path: "truck-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        let context = CIContext()
        let (w, h) = Self.size
        var random = SeededRandom(state: 3)
        let frames = try truth.shots.map { shot -> (wide: CVPixelBuffer, tele: CVPixelBuffer, depth: CVPixelBuffer) in
            let image = CIImage(contentsOf: infos[shot.photo].url)!
            let scale = CGAffineTransform(scaleX: Double(w) / image.extent.width, y: Double(h) / image.extent.height)
            let wide = Self.surface(w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
            let tele = Self.surface(w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
            context.render(image.transformed(by: scale), to: wide)
            context.render(
                image.transformed(
                    by: scale.concatenating(CGAffineTransform(scaleX: 1.8, y: 1.8)).concatenating(
                        CGAffineTransform(translationX: -0.4 * Double(w), y: -0.4 * Double(h)))), to: tele)
            // As the bent picture shows it: what the video shows at a pixel is somewhere else without distortion.
            let ideal = shot.distortion.corrected(shot.camera).resized(width: Self.depthSize.width, height: Self.depthSize.height)
            let values = try Self.depth(teacher, ideal)
            let own = shot.camera.resized(width: ideal.width, height: ideal.height)
            let depth = Self.surface(ideal.width, ideal.height, kCVPixelFormatType_DepthFloat16)
            CVPixelBufferLockBaseAddress(depth, [])
            for y in 0..<ideal.height
            {
                let row = (CVPixelBufferGetBaseAddress(depth)! + y * CVPixelBufferGetBytesPerRow(depth)).assumingMemoryBound(
                    to: Float16.self)
                for x in 0..<ideal.width
                {
                    let at =
                        shot.distortion.undo((SIMD2(Float(x) + 0.5, Float(y) + 0.5) - own.center) / own.focal) * ideal.focal + ideal.center
                    let z =
                        at.x >= 0 && at.y >= 0 && at.x < Float(ideal.width) && at.y < Float(ideal.height)
                        ? values[Int(at.y) * ideal.width + Int(at.x)] : .infinity
                    row[x] = z.isFinite ? Float16(z * metersPerUnit * .random(in: 0.99...1.01, using: &random)) : .nan
                }
            }
            CVPixelBufferUnlockBaseAddress(depth, [])
            return (wide, tele, depth)
        }
        let start = hostNanoseconds() + 500_000_000
        let step: Int64 = 100_000_000
        let info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "Truck", model: "iPhone", isMain: true, start: start, clockError: 0, date: Date(),
            lenses: [
                .init(name: .wide, width: w, height: h), .init(name: .telephoto, width: w, height: h)
            ])
        let writer = try CaptureWriter(
            .init(
                url: url, info: info, frameRate: 10, depth: CMVideoDimensions(width: 320, height: 180), hasSound: false,
                clock: CMClockGetHostTimeClock(), start: start))
        writer.end(at: start + Int64(frames.count) * step)
        for k in 0...frames.count
        {
            let at = start + Int64(k) * step
            let time = CMTime(value: at, timescale: 1_000_000_000)
            let frame = frames[min(k, frames.count - 1)]
            while hostNanoseconds() < at
            {
                try await Task.sleep(for: .milliseconds(2))
            }
            writer.addVideo(CaptureWriterTests.sample(frame.wide, time), lens: 0)
            writer.addVideo(CaptureWriterTests.sample(frame.tele, time), lens: 1)
            writer.addDepth(frame.depth, at: time)
        }
        let failure = await withCheckedContinuation { next in writer.finish { next.resume(returning: $0) } }
        try #require(failure == nil && writer.dropped == 0, "\(String(describing: failure)), \(writer.dropped) dropped")

        // Frames of both cameras, each with a lens of its own
        let taken = try Movie.photos(url, count: 160) { _ in }
        let second = taken.filter { $0.track != nil }
        #expect(
            taken.count >= 120 && (30...50).contains(second.count) && Set(PhotoInfo.lenses(taken)).count == 2
                && Set(taken.map(\.id)).count == taken.count, "\(taken.count), \(second.count)")
        let job = try SplatJob(device: device, photos: taken, model: Truck.model, settings: settings)
        let found = try job.findCameras()
        if let keep = ProcessInfo.processInfo.environment["KEEP_TAKE"]
        {
            try? FileManager.default.copyItem(at: url, to: URL(fileURLWithPath: keep))
        }
        #expect(found.shots.count >= taken.count - 4)
        let focal = { (isSecond: Bool) in
            PoseComparison.median(found.shots.filter { (taken[$0.photo].track != nil) == isSecond }.map { $0.camera.focal.x })
        }
        #expect(abs(focal(true) / focal(false) / 1.8 - 1) < 0.02, "\(focal(true)) \(focal(false))")

        // Meters come out right: how far cameras are from each other says how large the new units are.
        let ideal = Dictionary(uniqueKeysWithValues: found.shots.map { ($0.photo, $0.distortion.corrected($0.camera)) })
        let lidar = try #require(try Lidar(taken, found, ideal: ideal))
        let wide = found.shots.filter { taken[$0.photo].track == nil }
        let places = wide.map { shot in truth.shots[min(Int((taken[shot.photo].time!.seconds * 10).rounded()), 99)].camera.position }
        var ratios: [Float] = []
        for i in wide.indices
        {
            for j in 0..<i where simd_distance(places[i], places[j]) > 1
            {
                ratios.append(
                    simd_distance(wide[i].camera.position, wide[j].camera.position) / (simd_distance(places[i], places[j]) * metersPerUnit))
            }
        }
        print(
            "units per meter: \(lidar.scale) by LiDAR, \(PoseComparison.median(ratios)) by cameras; \(lidar.maps.count) of \(wide.count) maps, \(lidar.contradicting) left out"
        )
        #expect(
            abs(lidar.scale / PoseComparison.median(ratios) - 1) < 0.02 && lidar.contradicting <= 5
                && lidar.maps.keys.allSatisfy { taken[$0].track == nil })

        // Training from every fourth moment of the first camera shows what depth is good for.
        let few = Set(wide.enumerated().filter { $0.offset % 4 == 0 }.map(\.element.photo))
        let others = Set(found.shots.map(\.photo)).subtracting(few)
        var results: [Bool: (psnr: Double, off: Float)] = [:]
        for seed in 0..<(ProcessInfo.processInfo.environment["SEEDS"].flatMap(UInt64.init) ?? 1)
        {
            for usesLidar in [false, true]
            {
                settings.usesLidar = usesLidar
                settings.training.seed = seed
                let again = try SplatJob(device: device, photos: taken, model: Truck.model, settings: settings)
                let (trainer, held) = try again.makeTrainer(found, holdOut: others)
                #expect(again.log.contains { $0.hasPrefix("LiDAR") } == usesLidar)
                again.log.filter { $0.hasPrefix("LiDAR") }.forEach { print($0) }
                try again.train(trainer)
                let quality = try held.filter { $0.lens == held.map(\.lens).min() }.map {
                    ImageQuality(try trainer.render($0), $0.image.photo).psnr
                }
                var off: [Float] = []
                for (i, map) in lidar.maps where !few.contains(i)
                {
                    off += zip(try Self.depth(trainer, map.camera), map.values).compactMap { $1.isFinite ? abs($0 / $1 - 1) : nil }
                }
                results[usesLidar] = (quality.reduce(0, +) / Double(quality.count), PoseComparison.median(off))
                print(
                    "\(few.count) photos, LiDAR \(usesLidar ? "on" : "off"): held-out photos \(results[usesLidar]!.psnr) dB, depth off by \(results[usesLidar]!.off * 100)%, \(trainer.splatCount) splats"
                )
            }
        }
        #expect(results[true]!.off < results[false]!.off && results[true]!.psnr > results[false]!.psnr - 0.2)
    }
}
