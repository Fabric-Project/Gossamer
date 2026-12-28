import Accelerate
import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// A photo's features in upright strips, each from top to bottom: x, y and which one
    struct Strips
    {
        var low, width: Float, first: [UInt32], features: [SIMD4<Float>]

        /// Calls `body` with all that may be within `reach` of a place, and a few more.
        func near(_ at: SIMD2<Double>, _ reach: Double, _ body: (Int) -> Void)
        {
            let at = SIMD2<Float>(at)
            let reach = Float(reach) + 0.01
            let last = first.count - 2
            guard at.x + reach >= low, at.x - reach <= low + width * Float(last + 1) else
            {
                return
            }
            for strip in max(Int((at.x - reach - low) / width) - 1, 0)...min(max(Int((at.x + reach - low) / width) + 1, 0), last)
            {
                var i = Int(first[strip])
                var high = Int(first[strip + 1])
                let end = high
                while i < high
                {
                    let middle = (i + high) / 2
                    if features[middle].y < at.y - reach
                    {
                        i = middle + 1
                    }
                    else
                    {
                        high = middle
                    }
                }
                while i < end, features[i].y <= at.y + reach
                {
                    body(Int(features[i].z.bitPattern))
                    i += 1
                }
            }
        }
    }
}
