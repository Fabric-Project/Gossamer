import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

extension MatchCount
{
    var title: String { rawValue.capitalized }
    var note: String
    {
        switch self
        {
        case .fast: "8,192 details per photo. Enough for most."
        case .balanced: "12,288 details per photo. A little slower."
        case .high: "16,384 details per photo. Slowest."
        }
    }
}
