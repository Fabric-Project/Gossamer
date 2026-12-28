import Foundation
import simd

extension simd_float3x3
{
    init(_ m: simd_double3x3)
    {
        self.init(SIMD3<Float>(m[0]), SIMD3<Float>(m[1]), SIMD3<Float>(m[2]))
    }
}
