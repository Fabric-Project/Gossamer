import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite(.enabled(if: Benchmark.isDownloaded)) struct SavedSplatTests
{
    /// The same splat comes back, looks the same without photos, and learns on with them as well as if it had never been saved.
    @Test func goesOnWhereItWas() throws
    {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".gossamer")
        defer { try? FileManager.default.removeItem(at: folder) }
        let truck = Benchmark.root.appending(path: "tandt_db/tandt/truck")
        let all = PhotoInfo.collect([truck.appending(path: "images")]) { _ in }.photos
        let photos = stride(from: 0, to: 96, by: 4).map { all[$0] }
        let found = try KnownCameras.read(in: [truck])!.fit(photos).reconstruction
        var settings = SplatSettings()
        settings.longestSide = 400
        let device = MTLCreateSystemDefaultDevice()!
        let job = try SplatJob(device: device, photos: photos, model: truck, settings: settings, known: found)
        let trainer = try job.makeTrainer(found).trainer
        try trainer.train()
        let results = SavedSplat.Results(match: try trainer.photoMatch(), heldMatch: nil, loss: trainer.meanLoss(), seconds: 1)
        try found.save(to: folder, photos: photos, splat: trainer.saved(results), of: trainer, copiesMedia: true)

        let known = try KnownCameras(folder)
        let saved = try #require(known.saved?.splat)
        let media = known.saved!.findMedia(from: folder)
        #expect(media.missing.isEmpty && media.found.count == photos.count)
        #expect(media.found.allSatisfy { $0.path.contains(".gossamer/Media/") })
        let viewer = try Trainer(device: device, saved: saved, in: folder, origin: found.origin)
        let camera = found.shots[3].straightCamera.resized(width: 300, height: 168)
        #expect(try viewer.render(camera).rgba == trainer.render(camera).rgba)
        #expect(!viewer.hasPhotos)

        let copies = PhotoInfo.collect(media.found) { _ in }.photos
        let again = try known.fit(copies).reconstruction
        let next = try SplatJob(device: device, photos: copies, model: truck, settings: settings, known: again).makeTrainer(again).trainer
        try next.restore(saved, from: folder)
        #expect(abs(try next.photoMatch() - results.match) < 0.02)
        try next.refine(steps: 300)
        try trainer.refine(steps: 300)
        let (after, without) = (try next.photoMatch(), try trainer.photoMatch())
        print("saved \(results.match) dB, goes on to \(after) dB, without saving \(without) dB")
        #expect(after > results.match && after > without - 0.15)

        // Saved again over itself, it keeps its photos.
        try again.save(to: folder, photos: copies, splat: next.saved(results), of: next)
        #expect(try KnownCameras(folder).saved!.findMedia(from: folder).missing.isEmpty)
        let fewer = Array(copies.dropLast())
        let less = try known.fit(fewer).reconstruction
        let other = try SplatJob(device: device, photos: fewer, model: truck, settings: settings, known: less).makeTrainer(less).trainer
        #expect(throws: GossamerError.self) { try other.restore(saved, from: folder) }
        try Data([1, 2]).write(to: folder.appending(path: "splats.bin"))
        #expect(throws: GossamerError.self) { _ = try Trainer(device: device, saved: saved, in: folder, origin: nil) }
    }
}
