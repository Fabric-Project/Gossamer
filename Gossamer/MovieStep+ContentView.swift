import GossamerCore
import SwiftUI
import simd

extension MovieStep
{
    var title: String
    {
        switch self
        {
        case .findingCameras: "Finding cameras"
        case .preparing: "Reading frames"
        case .training: "Training"
        }
    }
}
