import Foundation
import Metal
import simd

extension FeatureFinder
{
    /// Matches `Keypoint` in Features.metal.
    struct Keypoint
    {
        var x, y: Float
        /// In pixels of the octave.
        var blur: Float
        var angle: Float
        var octave: UInt32
        /// Of the blurred image to read.
        var level: UInt32

        var size: Float { blur * Float(1 << octave) }
    }
}
