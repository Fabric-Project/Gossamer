import Foundation
import Metal
import simd

public struct SplatProgress: Sendable
{
    public var step: SplatStep
    /// Share of the step that is done.
    public var fraction: Double
    /// Seconds until the splat is done, as far as can be told.
    public var remaining: Double
}
