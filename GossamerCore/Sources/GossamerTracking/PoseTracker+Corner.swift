import Foundation
import simd

extension PoseTracker
{
    struct Corner: Sendable
    {
        /// Where it is in the last frame
        var at: SIMD2<Float>
        /// Where it was first seen from, and in which direction, with a z of 1
        var origin, ray: SIMD3<Float>
        /// 1 / how far along the ray it is, and how unsure that is (variance)
        var nearness, doubt: Float
        /// From where the nearness was last measured
        var measured: SIMD3<Float>
        var misses = 0

        var place: SIMD3<Float> { origin + ray / nearness }
    }
}
