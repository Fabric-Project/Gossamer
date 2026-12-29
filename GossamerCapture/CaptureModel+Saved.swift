import AVFoundation
import GossamerCapture
import GossamerCore
import Observation
import UIKit

extension CaptureModel
{
    struct Saved: Identifiable, Hashable
    {
        let url: URL, date: Date, bytes: Int64
        var id: URL { url }
        var title: String { url.deletingPathExtension().lastPathComponent }
        var isSplat: Bool { url.pathExtension == "ply" }
    }
}
