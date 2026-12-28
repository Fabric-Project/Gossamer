import GossamerCapture
import SwiftUI

extension RigStatus.Activity
{
    var title: String
    {
        switch self
        {
        case .preparing: "Getting ready"
        case .ready: "Ready"
        case .armed: "Starting"
        case .recording: "Recording"
        case .saving: "Saving"
        case .failed: "No camera"
        }
    }
}
