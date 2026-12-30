import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct TrigsbinFileTests
{
    /// Reads the file by the format's own rules: header, tensors, then the JSON that says where each one is.
    @Test func keepsStillAndMovingSplatsApart() throws
    {
        let splats = (0..<5).map { i in
            Splat(
                position: [Float(i), 0.1234567, -2], logScale: [-3, -2, -1], rotation: [2, 0, 0, 0], opacityLogit: Float(i),
                dc: [0.5, 0, 1])
        }
        let path = Motion(velocity: [1, 2, 3], time: 0.7, logDuration: -2)
        let rest = RasterizerTests.keptRest(count: 5)
        let model = try SplatModel(
            device: MTLCreateSystemDefaultDevice()!, geometry: splats.flatMap(\.floats), rest: rest,
            motion: [.still, path, .still, path, .still])
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).trigsbin")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.writeTrigsbin(to: url, frames: 60, frameRate: 30)

        let data = try Data(contentsOf: url)
        #expect(data.prefix(8) == Data("TRIGSBIN".utf8))
        func number(_ at: Int) -> Int
        {
            Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: UInt64.self) })
        }
        let manifest = try #require(JSONSerialization.jsonObject(with: data[number(16)..<number(16) + number(24)]) as? [String: Any])
        #expect(number(16) + number(24) == data.count)
        let still = try #require(manifest["static"] as? [String: Any])
        let clips = try #require(manifest["clips"] as? [[String: Any]])
        let moving = try #require(clips[0]["dynamic"] as? [String: Any])
        #expect(still["count"] as? Int == 3 && moving["count"] as? Int == 2)
        func values(_ group: [String: Any], _ name: String) throws -> [Float]
        {
            let tensor = try #require((group["tensors"] as? [String: [String: Any]])?[name])
            let start = number(32) + (tensor["byteOffset"] as! Int)
            return data[start..<start + (tensor["byteLength"] as! Int)].withUnsafeBytes { bytes in
                (0..<bytes.count / 4).map { bytes.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
            }
        }
        func halves(_ group: [String: Any], _ name: String) throws -> [Float]
        {
            let tensor = try #require((group["tensors"] as? [String: [String: Any]])?[name])
            let start = number(32) + (tensor["byteOffset"] as! Int)
            return data[start..<start + (tensor["byteLength"] as! Int)].withUnsafeBytes { bytes in
                (0..<bytes.count / 2).map { Float(bytes.loadUnaligned(fromByteOffset: $0 * 2, as: Float16.self)) }
            }
        }
        func kept(_ rows: [Int]) -> [Float]
        {
            rows.flatMap { row in Array(rest[row * 45..<row * 45 + 45]) }
        }
        #expect(try halves(still, "shN") == kept([0, 2, 4]))
        #expect(try halves(moving, "shN") == kept([1, 3]))
        #expect(try values(still, "means") == [0, 0.1234567, -2, 2, 0.1234567, -2, 4, 0.1234567, -2])
        #expect(try values(moving, "means") == [1, 0.1234567, -2, 3, 0.1234567, -2])
        #expect(try values(moving, "zeta_base_t") == [1, 2, 3, 1, 2, 3])
        #expect(try values(moving, "times") == [0.7, 0.7] && values(moving, "log_durations") == [-2, -2])
    }
}
