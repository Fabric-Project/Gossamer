import Foundation
import GossamerCore
import Observation
import UIKit
import os

extension SplatOptions
{
    enum Preset: String, CaseIterable
    {
        case fast = "Fast"
        case balanced = "Balanced"
        case full = "Full"

        var note: String
        {
            switch self
            {
            case .fast: "For a quick look."
            case .balanced: "Suits most captures."
            case .full: "The finest detail. Takes the longest, and warms up this iPhone the most."
            }
        }
    }
}
