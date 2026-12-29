import SwiftUI

/// What became of a stage
enum StageMark
{
    case waiting, current, done, failed

    var symbol: String?
    {
        switch self
        {
        case .waiting, .current: nil
        case .done: "checkmark.circle.fill"
        case .failed: "xmark.circle.fill"
        }
    }

    var color: Color { self == .failed ? .red : .green }

    var title: String
    {
        switch self
        {
        case .waiting: "Waiting"
        case .current: "Current"
        case .done: "Done"
        case .failed: "Failed"
        }
    }
}
