import CoreImage
import CoreMedia
import Foundation
import Metal
import Testing
import simd

@testable import GossamerCapture
@testable import GossamerCore

enum Truck
{
    static let root = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["GOSSAMER_DATA"]
            ?? URL(fileURLWithPath: #filePath).appending(path: "../../../../../Data").standardized.path)
    static let photos = root.appending(path: "tandt_db/tandt/truck/images"),
        model = URL(fileURLWithPath: #filePath).appending(path: "../../../../Model/vggt-mu-half.safetensors").standardized
    static var isPossible: Bool
    {
        FileManager.default.fileExists(atPath: photos.path)
            && ((try? FileManager.default.attributesOfItem(atPath: model.path)[.size] as? Int) ?? 0) > 1_000_000
    }
}
