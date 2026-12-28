import Foundation
import Metal
import simd

/// Matches `DetailStatistics` in Detail.metal, where `split` is packed.
struct DetailStatistics
{
    private var x: UInt32 = 0, y: UInt32 = 0, z: UInt32 = 0
    var views: UInt32 = 0, high: UInt32 = 0, low: UInt32 = 0

    var split: SIMD3<UInt32>
    {
        get { SIMD3(x, y, z) }
        set
        {
            x = newValue.x
            y = newValue.y
            z = newValue.z
        }
    }
}
