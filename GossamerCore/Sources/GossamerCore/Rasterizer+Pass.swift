import Metal
import simd

extension Rasterizer
{
    struct Pass
    {
        var uniforms: ViewUniforms
        var slot: Int
        var order, offsets, visible: MTLBuffer
        var pairSplats, ranges, slices, sliceOffsets, sliceStates: MTLBuffer?

        func projectedOffset() -> Int
        {
            slot * Int(uniforms.splatCount) * Rasterizer.projectedStride
        }
        func sumOffset() -> Int
        {
            slot * Int(uniforms.splatCount) * Rasterizer.sumStride
        }
    }
}
