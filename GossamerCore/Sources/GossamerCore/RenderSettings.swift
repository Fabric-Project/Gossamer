import Foundation
import Metal
import simd

public struct RenderSettings: Sendable
{
    public var background: SIMD3<Float> = .zero
    /// Contributions below this alpha are dropped, which also bounds each splat's footprint.
    public var minAlpha: Float = 1 / 256
    /// A pixel stops blending once its transmittance reaches this.
    public var stopTransmittance: Float = 1 / 8192
    /// Scales the squared radius of the ellipse that decides which tiles a splat is drawn in. Below 1, faint rims are
    /// cut off at tile edges in exchange for speed. Render with the value used in training.
    public var coverage: Float = 1

    /// Tiles with more splats than this are worked on in parallel slices. Only affects speed.
    var sliceLength = 512
    /// Above 0, shows this divided by depth in red, instead of colors.
    var nearness: Float = 0
    /// The share of splats that are left out at random, which `seed` picks. The others get more opaque to make up for it.
    var dropout: Float = 0
    var seed: UInt32 = 0

    public init() {}
}
