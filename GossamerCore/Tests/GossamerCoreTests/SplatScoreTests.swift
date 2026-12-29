import Foundation
import Metal
import Testing
import simd
@testable import GossamerCore

@Suite struct SplatScoreTests {
    static func temporary(_ name: String) -> URL { FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString)\(name)") }

    @Test func readsBackWhatItWrites() throws {
        let splats = RasterizerTests.scene(count: 5), rest = RasterizerTests.rest(count: 5), device = MTLCreateSystemDefaultDevice()!
        var geometry = splats.flatMap(\.floats)
        geometry[14] = .nan // One broken splat
        let url = Self.temporary(".ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try SplatModel(device: device, geometry: geometry, rest: rest).writePLY(to: url)
        let (model, dropped) = try SplatModel.read(ply: url, device: device)
        #expect(dropped == 1 && model.count == 4)
        #expect(model.geometry.array(of: Float.self, count: 56) == Array(geometry[0..<14] + geometry[28...]))
        #expect(model.rest.array(of: Float.self, count: 180) == Array(rest[0..<45] + rest[90...]))
    }

    /// Other trainers order properties differently, add their own, and may stop at degree 1.
    @Test func readsOtherLayouts() throws {
        let names = ["opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_rest_0", "f_rest_1", "f_rest_2", "f_rest_3", "f_rest_4", "f_rest_5", "f_rest_6",
                     "f_rest_7", "f_rest_8", "f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "scale_1", "scale_2", "x", "y", "z"]
        var data = Data(("ply\r\nformat binary_little_endian 1.0\r\ncomment x\r\nelement vertex 1\r\nproperty uchar label\r\n"
            + names.map { "property float \($0)\r\n" }.joined() + "end_header\r\n").utf8) + [9]
        for i in names.indices { withUnsafeBytes(of: Float(i + 1)) { data.append(contentsOf: $0) } }
        let url = Self.temporary(".ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try data.write(to: url)
        let model = try SplatModel.read(ply: url, device: MTLCreateSystemDefaultDevice()!).model
        #expect(model.geometry.array(of: Float.self, count: 14) == [21, 22, 23, 18, 19, 20, 2, 3, 4, 5, 1, 15, 16, 17])
        // By color in the file, by coefficient here
        #expect(model.rest.array(of: Float.self, count: 45) == [6, 9, 12, 7, 10, 13, 8, 11, 14] + [Float](repeating: 0, count: 36))
        try data.dropLast(4).write(to: url)
        #expect(throws: GossamerError.self) { try SplatModel.read(ply: url, device: MTLCreateSystemDefaultDevice()!) }
    }

    /// One round splat in front of the camera, against the original 3DGS formula.
    @Test func classicFilterWidensWithoutDimming() throws {
        let camera = Camera(focal: [100, 100], center: [16.5, 16.5], width: 33, height: 33)
        let splat = Splat(position: [0, 0, 2], logScale: SIMD3(repeating: log(0.02)), rotation: [1, 0, 0, 0], opacityLogit: 0, dc: SIMD3(repeating: 0.5 / 0.28209479))
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let model = try SplatModel(device: gpu.device, geometry: splat.floats, rest: nil)
        for (classic, variance, dimming) in [(true, Float(1.3), Float(1)), (false, 1.1, 1 / 1.1)] {
            let image = try Rasterizer(gpu: gpu, classic: classic).render(model, camera: camera, degree: 0, settings: RenderSettings()).1.array(of: SIMD4<Float>.self, count: 33 * 33)
            for offset in 0..<3 { #expect(abs(image[16 * 33 + 16 + offset].x - 0.5 * dimming * exp(-Float(offset * offset) / (2 * variance))) < 2e-3) }
        }
    }

    @Test func colorMatchingForgivesExposureOnly() {
        var random = SeededGenerator(state: 3)
        let photo = Photo(width: 32, height: 32, rgba: (0..<4096).map { _ in .random(in: 40...200, using: &random) })
        let darker = Photo(width: 32, height: 32, rgba: photo.rgba.map { UInt8(Float($0) * 0.5 + 10) })
        let unrelated = Photo(width: 32, height: 32, rgba: photo.rgba.reversed())
        #expect(darker.psnr(photo) < 20 && darker.colorMatched(to: photo) > 45)
        #expect(unrelated.colorMatched(to: photo) < 20)
    }

    @Test func axisTurnsAreAllDifferentRotations() {
        let turns = SplatScorer.axisTurns
        #expect(turns.count == 24 && abs(turns[0].real) > 0.999)
        for i in turns.indices { for j in 0..<i { #expect(abs(simd_dot(turns[i].vector, turns[j].vector)) < 0.9) } }
    }

    @Test(.enabled(if: Benchmark.hasStump)) func setsLeaveOutEveryEighthPhoto() throws {
        let original = try ColmapScene(folder: Benchmark.stump, images: "images_4"), output = Self.temporary("")
        defer { try? FileManager.default.removeItem(at: output) }
        #expect(try BenchmarkSet.write(scene: Benchmark.stump, images: "images_4", to: output) == (125, 109))
        let all = try ColmapScene(folder: output.appending(path: BenchmarkSet.all), images: "images")
        let training = try ColmapScene(folder: output.appending(path: BenchmarkSet.training), images: "images", holdOut: false)
        #expect(all.test.map(\.url.lastPathComponent) == original.test.map(\.url.lastPathComponent))
        #expect(training.train.map(\.url.lastPathComponent) == original.train.map(\.url.lastPathComponent))
        #expect(try FileManager.default.contentsOfDirectory(atPath: output.appending(path: "\(BenchmarkSet.training)/images").path).count == 109)
        #expect(all.points.count == original.points.count && training.points.count > original.points.count * 9 / 10)
        for (a, b) in zip(training.train, original.train) {
            #expect(simd_distance(a.camera.focal, b.camera.focal) < 1e-2 && a.camera.position == b.camera.position)
        }
        #expect(throws: GossamerError.self) { try BenchmarkSet.write(scene: Benchmark.stump, images: "images_4", to: output) }
    }
}
