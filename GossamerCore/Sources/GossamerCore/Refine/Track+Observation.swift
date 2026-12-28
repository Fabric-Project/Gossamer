import Accelerate
import Foundation
import GossamerTracking
import simd

extension Track
{
    struct Observation: Sendable
    {
        var photo: Int
        var position: SIMD2<Float>
        var color: SIMD3<UInt8> = .zero
        var feature = 0
    }
}
