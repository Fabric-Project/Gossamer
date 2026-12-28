import Metal
import simd

extension Rasterizer
{
    struct Pass
    {
        var uniforms: ViewUniforms
        var slot: Int
        var order, offsets, visible: MTLBuffer
        /// Whether the backward pass also collects what `DensityStatistics` needs
        var collectsStatistics = false
        var pairSplats, ranges, slices, sliceOffsets, sliceStates, image: MTLBuffer?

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
