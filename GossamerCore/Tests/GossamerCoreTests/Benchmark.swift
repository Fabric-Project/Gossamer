import Foundation
import GossamerCore
import Testing
import simd

/// The benchmark scenes. Tests that need them are skipped where they are not downloaded.
enum Benchmark
{
    static let root = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["GOSSAMER_DATA"]
            ?? URL(fileURLWithPath: #filePath).appending(path: "../../../../../Data").standardized.path)
    static var isDownloaded: Bool
    {
        FileManager.default.fileExists(atPath: root.appending(path: "tandt_db/tandt/truck/sparse/0/images.bin").path)
    }
    static let stump = root.appending(path: "mipnerf360/stump")
    static var hasStump: Bool { isDownloaded && FileManager.default.fileExists(atPath: stump.appending(path: "sparse/0/images.bin").path) }
    static let model = URL(fileURLWithPath: #filePath).appending(path: "../../../../Model/vggt-mu-half.safetensors").standardized
    static var hasModel: Bool { isThere(model) }
    /// Not only Git LFS's note of where it is
    static func isThere(_ model: URL) -> Bool
    {
        ((try? FileManager.default.attributesOfItem(atPath: model.path)[.size] as? Int) ?? 0) > 1_000_000
    }
}
