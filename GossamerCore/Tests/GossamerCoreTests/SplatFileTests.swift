import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite struct SplatFileTests
{
    /// The layout every 3DGS viewer reads: named float properties, with harmonics grouped by color.
    @Test func writesTheStandardLayout() throws
    {
        let splats = RasterizerTests.scene(count: 3)
        let rest = RasterizerTests.keptRest(count: 3)
        let model = try SplatModel(device: MTLCreateSystemDefaultDevice()!, geometry: splats.flatMap(\.floats), rest: rest)
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.writePLY(to: url)

        let data = try Data(contentsOf: url)
        let end = try #require(data.range(of: Data("end_header\n".utf8))).upperBound
        let lines = String(decoding: data[..<end], as: UTF8.self).split(separator: "\n")
        #expect(lines.prefix(3) == ["ply", "format binary_little_endian 1.0", "element vertex 3"])
        let names = lines.filter { $0.hasPrefix("property float ") }.map { String($0.dropFirst(15)) }
        #expect(names.count == 62 && data.count == end + 3 * 62 * 4)
        func value(_ i: Int, _ name: String) throws -> Float
        {
            let column = try #require(names.firstIndex(of: name))
            return data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: end + (i * 62 + column) * 4, as: Float.self) }
        }
        for i in 0..<3
        {
            #expect(try ["x", "y", "z"].map { try value(i, $0) } == [splats[i].position.x, splats[i].position.y, splats[i].position.z])
            #expect(try value(i, "opacity") == splats[i].opacityLogit)
            #expect(try value(i, "scale_2") == splats[i].logScale.z)
            #expect(try value(i, "rot_0") == splats[i].rotation.x && value(i, "rot_3") == splats[i].rotation.w)
            #expect(try value(i, "f_dc_1") == splats[i].dc.y)
            for (k, c) in [(0, 0), (14, 0), (0, 1), (7, 2)]
            {
                #expect(try value(i, "f_rest_\(c * 15 + k)") == rest[i * 45 + k * 3 + c])
            }
        }
    }

    /// More splats than are written at once, over a file that is already there
    @Test func writesManySplatsOverAnOldFile() throws
    {
        let count = 70_000
        let floats = Splat.floatCount
        let geometry = (0..<count * floats).map { Float($0) }
        let rest = (0..<count * 45).map { Float($0 % 2039) } // 16 bits hold these exactly.
        let model = try SplatModel(device: MTLCreateSystemDefaultDevice()!, geometry: geometry, rest: rest)
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("old".utf8).write(to: url)
        try model.writePLY(to: url)

        let data = try Data(contentsOf: url)
        let start = try #require(data.range(of: Data("end_header\n".utf8))).upperBound
        #expect(data.count == start + count * 62 * 4)
        for splat in [0, 65_535, 65_536, count - 1]
        {
            let record = (0..<62).map { column in
                data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: start + (splat * 62 + column) * 4, as: Float.self) }
            }
            #expect(record[0] == geometry[splat * floats] && record[3...5].allSatisfy { $0 == 0 })
            #expect(record[9] == rest[splat * 45] && record[53] == rest[splat * 45 + 44] && record[61] == geometry[splat * floats + 9])
        }
    }

    /// A million splats make a file of 248 MB, and saving must not need that much memory on top of the splats.
    @Test func savingTakesLittleMemory() throws
    {
        let count = 1_000_000
        let device = MTLCreateSystemDefaultDevice()!
        let model = try SplatModel(
            device: device, geometry: [Float](repeating: 1, count: count * Splat.floatCount), rest: [Float](repeating: 2, count: count * 45)
        )
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: url) }

        // Tests that run at the same time may take memory too, but hardly every time.
        var least = Int.max
        for _ in 0..<5 where least > 120_000_000
        {
            let watch = MemoryWatch()
            try model.writePLY(to: url)
            least = min(least, watch.finish())
        }
        let size = try #require(url.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        #expect(size > count * 62 * 4)
        #expect(least < 120_000_000, "\(least / 1_000_000) MB more than before")
    }

    /// Without the higher harmonics, the rest is where its names say.
    @Test(arguments: [0, 1, 2]) func leavesOutHigherHarmonics(degree: Int) throws
    {
        let splats = RasterizerTests.scene(count: 3)
        let rest = RasterizerTests.keptRest(count: 3)
        let rests = degree * (degree + 2)
        let model = try SplatModel(device: MTLCreateSystemDefaultDevice()!, geometry: splats.flatMap(\.floats), rest: rest)
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.writePLY(to: url, degree: degree)

        let data = try Data(contentsOf: url)
        let end = try #require(data.range(of: Data("end_header\n".utf8))).upperBound
        let names = String(decoding: data[..<end], as: UTF8.self).split(separator: "\n").filter { $0.hasPrefix("property float ") }.map {
            String($0.dropFirst(15))
        }
        #expect(names.count == 17 + 3 * rests && data.count == end + 3 * names.count * 4)
        func value(_ i: Int, _ name: String) throws -> Float
        {
            let column = try #require(names.firstIndex(of: name))
            return data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: end + (i * names.count + column) * 4, as: Float.self) }
        }
        for i in 0..<3
        {
            #expect(
                try value(i, "opacity") == splats[i].opacityLogit && value(i, "scale_2") == splats[i].logScale.z
                    && value(i, "rot_3") == splats[i].rotation.w)
            for c in 0..<3
            {
                for k in 0..<rests
                {
                    #expect(try value(i, "f_rest_\(c * rests + k)") == rest[i * 45 + k * 3 + c])
                }
            }
        }
    }
}
