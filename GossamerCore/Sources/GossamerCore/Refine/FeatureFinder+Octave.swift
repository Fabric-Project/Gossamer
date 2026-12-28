import Foundation
import Metal
import simd

extension FeatureFinder
{
    /// Matches `Octave` in Features.metal: where the blurred versions of one image size are.
    struct Octave { var width, height, offset, index: UInt32 }
}
