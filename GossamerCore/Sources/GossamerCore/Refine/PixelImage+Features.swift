import Foundation
import Metal
import simd

extension PixelImage
{
    /// Whether 9 x 9 pixels around `at` have another color on average than in `other`.
    func differs(from other: PixelImage, at: SIMD2<Float>, by limit: Int32 = 10) -> Bool
    {
        let a = pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let b = other.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let x = min(max(Int(at.x), 4), width - 5)
        let y = min(max(Int(at.y), 4), height - 5)
        var sum = SIMD4<Int32>.zero
        for v in y - 4...y + 4
        {
            for u in x - 4...x + 4
            {
                sum &+= SIMD4<Int32>(truncatingIfNeeded: a[v * width + u]) &- SIMD4<Int32>(truncatingIfNeeded: b[v * width + u])
            }
        }
        return max(abs(sum.x), abs(sum.y), abs(sum.z)) > limit * 81
    }
}
