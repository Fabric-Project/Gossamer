import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

/// How large the photos are that a splat learns from.
enum TrainingSize: String, CaseIterable, Identifiable
{
    case fast = "Fast"
    case balanced = "Balanced"
    case full = "Full"

    var id: Self { self }
    var longestSide: Int?
    {
        switch self
        {
        case .fast: 1000
        case .balanced: 1600
        case .full: nil
        }
    }
    var note: String
    {
        switch self
        {
        case .fast: "Up to 1000 pixels. Quickest."
        case .balanced: "Up to 1600 pixels. Sharper."
        case .full: "Original size. Slowest, needs the most memory."
        }
    }
}
