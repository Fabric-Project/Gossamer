import Foundation
import Metal
import Testing

@testable import GossamerCore

/// Training on photos that are kept on the disk
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded)) struct PicturesOnDiskTests
{
    private static func job(onDisk: Bool, photos count: Int = 251) throws -> SplatJob
    {
        let truck = Benchmark.root.appending(path: "tandt_db/tandt/truck")
        let photos = Array(PhotoInfo.collect([truck.appending(path: "images")]) { _ in }.photos.prefix(count))
        let known = try #require(try KnownCameras.read(in: [truck])).fit(photos).reconstruction
        let job = try SplatJob(device: MTLCreateSystemDefaultDevice()!, photos: photos, model: truck, known: known)
        job.mostPictureMemory = onDisk ? 0 : .max
        return job
    }

    private static func trainer(_ job: SplatJob) throws -> (trainer: Trainer, bytes: Int)
    {
        let watch = MemoryWatch()
        defer { _ = watch.finish() }
        let trainer = try job.makeTrainer(job.findCameras()).trainer
        return (trainer, watch.now)
    }

    @Test func pixelsAreTheSameAtAllSizes() throws
    {
        let disk = try Self.trainer(Self.job(onDisk: true, photos: 20)).trainer
        let memory = try Self.trainer(Self.job(onDisk: false, photos: 20)).trainer
        #expect(disk.targets.count == 20 && memory.targets.count == 20)
        for (a, b) in zip(disk.targets.joined(), memory.targets.joined())
        {
            guard case .file = a.pixels, case .memory = b.pixels else
            {
                Issue.record("not where they should be")
                return
            }
            let size = b.camera.width * b.camera.height * 4
            #expect(a.camera.width == b.camera.width && a.camera.height == b.camera.height)
            #expect(try memcmp(a.pixels.buffer().contents(), b.pixels.buffer().contents(), size) == 0)
        }
    }

    @Test func takesLessMemoryForAnEquallyGoodSplat() throws
    {
        var matches: [Double] = []
        var bytes: [Int] = []
        for onDisk in [true, false]
        {
            let job = try Self.job(onDisk: onDisk)
            let made = try Self.trainer(job)
            #expect(job.log.contains { $0.contains("on the disk") } == onDisk)
            let start = Date()
            try job.train(made.trainer)
            matches.append(try made.trainer.photoMatch())
            bytes.append(made.bytes)
            print("on disk \(onDisk): \(matches.last!) dB, \(made.bytes / 1_000_000) MB, \(Date().timeIntervalSince(start)) s")
        }
        #expect(abs(matches[0] - matches[1]) < 0.3)
        #expect(bytes[1] - bytes[0] > 400_000_000, "\(bytes)")
    }
}
