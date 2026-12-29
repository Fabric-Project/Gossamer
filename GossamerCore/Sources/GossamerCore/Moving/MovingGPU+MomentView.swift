import Metal
import simd

extension MovingGPU
{
    /// What one camera saw at one moment, and how far away that was. `gain` evens out its exposure.
    struct MomentView
    {
        var camera: Int, moment: Int, picture: PixelImage, map: DepthMap, gain: SIMD3<Float>
    }
}
