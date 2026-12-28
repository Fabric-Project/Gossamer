import Charts
import GossamerCore
import SwiftUI
import simd

extension SplatStep
{
    var title: String
    {
        switch self
        {
        case .findingCameras: "Finding cameras"
        case .placingPhotos: "Placing photos"
        case .training: "Training"
        }
    }
}
