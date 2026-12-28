import Foundation
import Metal
import simd

extension Detail
{
    struct Level
    {
        var size, tensorSize, bandSize: SIMD2<UInt32>
        var inverseScaleSquared: Float
        var isFirst: UInt32
    }
}
