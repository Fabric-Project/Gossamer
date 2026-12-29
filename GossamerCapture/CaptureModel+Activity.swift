import AVFoundation
import GossamerCapture
import GossamerCore
import Observation
import UIKit

extension CaptureModel
{
    enum Activity: Equatable
    {
        case starting, ready, armed
        case recording(since: Date)
        case saving
        case unavailable(String)
    }
}
