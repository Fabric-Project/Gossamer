import Metal
import simd

extension Rasterizer
{
    struct Pass
    {
        var uniforms: ViewUniforms
        var slot: Int
        /// Splats that the view sees, front to back, the first pair of each, and how many they are
        var order, offsets, visible: MTLBuffer
        /// Whether the backward pass also collects what `DensityStatistics` needs
        var collectsStatistics = false
        var pairSplats, ranges, slices, sliceOffsets, sliceStates, image: MTLBuffer?

        /// The GPU must be done with step 1.
        var visibleCount: Int { Int(visible.contents().load(as: UInt32.self)) }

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
