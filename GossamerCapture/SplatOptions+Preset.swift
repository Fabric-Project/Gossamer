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
    }
}
