import CoreMedia
import Foundation
import GossamerTracking
import Metal
import Synchronization
import simd

extension TakeAlignment
{
    /// What takes one way to another: `side` turns around the vertical.
    struct Move: Sendable
    {
        var scale: Float = 1, side: Float = 0, shift = SIMD3<Float>.zero
        var similarity: Similarity { Similarity(scale: scale, rotation: simd_quatf(angle: side, axis: [0, 0, 1]), translation: shift) }

        /// The one that fits best. Heights must be the same in both.
        init?(_ pairs: some Collection<(from: SIMD3<Float>, to: SIMD3<Float>)>)
        {
            let n = Float(pairs.count)
            let a = pairs.reduce(SIMD3<Float>.zero) { $0 + $1.from } / n
            let b = pairs.reduce(SIMD3<Float>.zero) { $0 + $1.to } / n
            var along: Float = 0
            var across: Float = 0
            var up: Float = 0
            var spread: Float = 0
            for (from, to) in pairs
            {
                let p = from - a
                let q = to - b
                along += p.x * q.x + p.y * q.y
                across += p.x * q.y - p.y * q.x
                up += p.z * q.z
                spread += simd_length_squared(p)
            }
            guard spread > 1e-6 else
            {
                return nil
            }
            side = atan2(across, along)
            scale = (simd_length(SIMD2(along, across)) + up) / spread
            shift = b - scale * simd_quatf(angle: side, axis: [0, 0, 1]).act(a)
        }
    }
}
