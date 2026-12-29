import GossamerCore
import SwiftUI
import simd

extension MovieStep
{
    /// `isKnown` if the cameras were there from the start
    func title(isKnown: Bool) -> String
    {
        switch self
        {
        case .findingCameras: isKnown ? "Checking cameras" : "Finding cameras"
        case .preparing: "Reading frames"
        case .training: "Training"
        }
    }
}
