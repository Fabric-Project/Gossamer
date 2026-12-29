import Foundation
import Metal
import simd

extension LeftOut
{
    public enum Reason: Sendable, Equatable
    {
        /// Blurred, dark, or of something plain.
        case noDetail
        /// No other photo shows the same things.
        case noMatches
        /// It overlaps with other photos, but those are left out too: nothing ties them to the rest.
        case onlyMatchesLeftOut
        /// It has things in common with the rest, but they fit no single place, as when things look alike.
        case unclear
        /// The cameras came from a file, which has none for it.
        case notInFile
    }
}
