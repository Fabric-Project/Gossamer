import SwiftUI

/// One thing to know about what was dropped
struct ImportNote: Hashable
{
    enum Level { case good, info, warning, problem, waiting }

    let level: Level, text: String

    init(_ level: Level, _ text: String)
    {
        self.level = level
        self.text = text
    }

    var symbol: String
    {
        switch level
        {
        case .good: "checkmark.circle.fill"
        case .info: "info.circle"
        case .warning: "exclamationmark.triangle.fill"
        case .problem: "xmark.octagon.fill"
        case .waiting: "clock"
        }
    }

    var color: Color
    {
        switch level
        {
        case .good: .green
        case .info, .waiting: .secondary
        case .warning: .orange
        case .problem: .red
        }
    }
}
