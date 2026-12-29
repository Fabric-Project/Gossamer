import Metal
import simd

extension MovingGPU
{
    struct Carving
    {
        var rotation: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>), translation, origin, step: SIMD4<Float>, focal, center: SIMD2<Float>,
            size: SIMD2<UInt32>, cells, needed: UInt32
    }
}
