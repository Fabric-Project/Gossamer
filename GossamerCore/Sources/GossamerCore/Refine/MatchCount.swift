import Foundation
import Metal
import simd

/// How many details are compared per photo at most. More can hold photos in place that overlap little. The time to compare
/// them grows with the square.
public enum MatchCount: String, CaseIterable, Sendable
{
    case fast, balanced, high

    var details: Int
    {
        switch self
        {
        case .fast: 8192
        case .balanced: 12288
        case .high: 16384
        }
    }
}
