import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

/// Settings that go together. The others depend on the photos, or on what the splat is for.
enum Preset: String, CaseIterable
{
    case fast = "Fast"
    case balanced = "Balanced"
    case full = "Full"

    var values: (size: TrainingSize, matches: MatchCount, retries: Int, stepsPerPhoto: Double, stepsPerFrame: Double)
    {
        switch self
        {
        case .fast: (.fast, .fast, 0, TrainingOptions.usualStepsPerPhoto, MovieSettings.usualStepsPerFrame)
        case .balanced: (.balanced, .fast, 1, TrainingOptions.usualStepsPerPhoto, MovieSettings.usualStepsPerFrame)
        case .full: (.full, .high, 2, 3 * TrainingOptions.usualStepsPerPhoto, MovieSettings.mostStepsPerFrame)
        }
    }
}
