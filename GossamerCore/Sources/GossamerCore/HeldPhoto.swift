import Foundation
import Metal
import simd

/// A photo that was left out of training, to compare with a render.
public struct HeldPhoto: Sendable
{
    public var image: PixelImage
    public var camera: Camera
    /// For `Trainer.render`
    public var lens: Int
    public var exposure: Float
    var part = PPISP.Part()
}
