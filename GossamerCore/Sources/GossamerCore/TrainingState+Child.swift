import Dispatch
import Foundation
import Metal
import simd

extension TrainingState
{
    /// A new splat made from an existing one, whose harmonics it copies.
    struct Child
    {
        var parent: Int32
        var splat: Splat
    }
}
