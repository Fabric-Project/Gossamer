import Metal
import simd

extension MovingGPU
{
    struct DepthCamera
    {
        var rotation: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>), translation: SIMD4<Float>, focal, center: SIMD2<Float>,
            size: SIMD2<UInt32>

        init(_ c: Camera)
        {
            rotation = (SIMD4(c.rotation.0, 0), SIMD4(c.rotation.1, 0), SIMD4(c.rotation.2, 0))
            translation = SIMD4(c.translation, 0)
            focal = c.focal
            center = c.center
            size = SIMD2(UInt32(c.width), UInt32(c.height))
        }
    }
}
