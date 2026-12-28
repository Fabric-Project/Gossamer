import Foundation
import GossamerCore

extension ReferenceRenderer
{
    struct Flat
    {
        var depth, mx, my, a, b, c, opacity: Double
        var color: SIMD3<Double>
        var frozen: Frozen
    }
}
