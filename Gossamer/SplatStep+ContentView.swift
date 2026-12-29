import GossamerCore
import SwiftUI
import simd

extension SplatStep
{
    /// `isKnown` if the cameras were there from the start, `refines` if the phone recorded the cameras already
    func title(refines: Bool, isKnown: Bool = false) -> String
    {
        switch self
        {
        case .findingCameras: isKnown ? "Checking cameras" : refines ? "Cameras from the iPhone" : "Finding cameras"
        case .placingPhotos: isKnown ? "Preparing photos" : refines ? "Refining cameras" : "Placing photos"
        case .training: "Training"
        }
    }
}
