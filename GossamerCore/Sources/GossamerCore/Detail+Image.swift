import Foundation
import Metal
import simd

extension Detail
{
    struct Image
    {
        var buffer: MTLBuffer
        var size: SIMD2<UInt32>
        var pixels: Int { Int(size.x * size.y) }
    }
}
