import GossamerCore
import SwiftUI
import simd

extension SplatStep
{
    /// `refines` if the phone recorded the cameras already
    func title(refines: Bool) -> String
    {
        switch self
        {
        case .findingCameras: refines ? "Cameras from the iPhone" : "Finding cameras"
        case .placingPhotos: refines ? "Refining cameras" : "Placing photos"
        case .training: "Training"
        }
    }
}
