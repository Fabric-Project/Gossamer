import Metal
import simd

extension SceneRenderer
{
    struct Uniforms
    {
        var right, down, ahead: SIMD4<Float>
        var focal, center, size: SIMD2<Float>
        var width: Float
    }
}
