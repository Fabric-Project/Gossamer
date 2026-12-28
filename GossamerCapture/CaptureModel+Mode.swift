import AVFoundation
import GossamerCapture
import GossamerCore
import Observation
import UIKit

extension CaptureModel
{
    /// A splat made on this phone, or one view of a moving scene for Gossamer on a Mac
    enum Mode: String, CaseIterable, Identifiable
    {
        case splat = "3D"
        case moving = "4D"
        var id: String { rawValue }
    }
}
