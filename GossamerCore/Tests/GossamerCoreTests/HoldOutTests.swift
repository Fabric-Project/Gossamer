import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// Photos kept out of training must not reach it in any way, or their PSNR says nothing.
@Suite(.enabled(if: Benchmark.hasModel)) struct HoldOutTests
{
    private static func job(_ photos: [PhotoInfo]) throws -> SplatJob
    {
        var settings = SplatSettings()
        settings.holdsOut = true
        let device = try #require(MTLCreateSystemDefaultDevice())
        return try SplatJob(device: device, photos: photos, model: Benchmark.model, settings: settings)
    }

    private static func reconstruction(_ cameras: [Camera]) -> Reconstruction
    {
        var random = SeededRandom(state: 41)
        let points = (0..<200).map { _ in
            ColmapScene.Point(position: .random(in: -2...2, using: &random), color: SIMD3(200, 100, 50))
        }
        let shots = cameras.enumerated().map { Reconstruction.Shot(photo: $0, camera: $1, distortion: Distortion(), support: 100) }
        return Reconstruction(shots: shots, points: points, leftOut: [], medianError: 0)
    }

    private static func camera(_ index: Int, width: Int, height: Int, turn: simd_float3x3 = matrix_identity_float3x3) -> Camera
    {
        let rows = turn.transpose
        return Camera(
            rotation: (rows[0], rows[1], rows[2]), translation: turn * SIMD3(Float(index) * 0.1, 0, 0),
            focal: SIMD2(repeating: Float(width) / 2), center: SIMD2(Float(width), Float(height)) / 2, width: width, height: height)
    }

    private static func gray(_ level: UInt8, width: Int, height: Int) throws -> URL
    {
        try Photo(width: width, height: height, rgba: [UInt8](repeating: level, count: width * height * 4)).save()
    }

    /// If the sides of one panorama were split up, training would see what is around the held-out ones from the very same place.
    @Test func panoramasAreHeldOutWhole() throws
    {
        let files = try (0..<13).map { try Self.gray(UInt8(100 + $0), width: 128, height: 64) }
        defer { files.forEach { try? FileManager.default.removeItem(at: $0) } }
        let sides = Panorama.cuts(width: 128)
        let photos = try files.flatMap { file in try sides.map { side in try PhotoInfo(side, of: PhotoInfo(file)) } }
        let job = try Self.job(photos)
        let found = Self.reconstruction(
            photos.indices.map { Self.camera($0 / 6, width: sides[0].width, height: sides[0].height, turn: sides[$0 % 6].side.turn) })

        let heldOut = job.heldOut(found)
        #expect(heldOut == Set(4 * 6..<5 * 6).union(12 * 6..<13 * 6))
        let held = try job.makeTrainer(found, holdOut: heldOut).held
        #expect(held.count == 12)
        #expect(Set(held.map { $0.image.photo.rgba[0] }) == [104, 112], "their own pictures")
    }

    @Test func trainingStartsTheSameWhateverHeldOutPhotosShow() throws
    {
        let heldOut = 4
        let starts = try [UInt8(30), 220].map { level -> [Float] in
            let files = try (0..<10).map { try Self.gray($0 == heldOut ? level : 120, width: 96, height: 64) }
            defer { files.forEach { try? FileManager.default.removeItem(at: $0) } }
            let job = try Self.job(files.map { try PhotoInfo($0) })
            let found = Self.reconstruction(files.indices.map { Self.camera($0, width: 96, height: 64) })
            #expect(job.heldOut(found) == [heldOut])
            let (trainer, held) = try job.makeTrainer(found, holdOut: job.heldOut(found))
            #expect(held.map { $0.image.photo.rgba[0] } == [level])
            #expect(abs(try trainer.photoMatch(held) ?? 0) > 0)
            let model = trainer.state.model
            return model.geometry.array(of: Float.self, count: model.count * Splat.floatCount)
        }
        #expect(starts[0] == starts[1] && !starts[0].isEmpty)
    }
}
