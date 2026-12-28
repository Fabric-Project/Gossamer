import CoreMedia
import Foundation
import GossamerTracking
import Metal
import Synchronization
import simd

extension DepthPicture
{
    /// How far away what is at `place` is, a share of the picture's size, but not at edges, where near and far mix. Nil if LiDAR can't tell.
    func meters(at place: SIMD2<Float>, from nearest: Float) -> Float?
    {
        let x = min(max(Int(place.x * Float(width)), 1), width - 2)
        let y = min(max(Int(place.y * Float(height)), 1), height - 2)
        let i = y * width + x
        let z = meters[i]
        guard z > nearest, z < 4, abs(meters[i + 1] - meters[i - 1]) < 0.05 * z, abs(meters[i + width] - meters[i - width]) < 0.05 * z
        else
        {
            return nil
        }
        return z
    }
}
