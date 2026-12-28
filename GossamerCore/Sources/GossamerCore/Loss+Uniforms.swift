import Metal

extension Loss
{
    struct Uniforms
    {
        var size: SIMD2<UInt32>
        var l1, l2, dssim: Float
    }
}
