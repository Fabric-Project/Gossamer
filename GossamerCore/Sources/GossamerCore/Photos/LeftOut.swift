import Foundation
import Metal
import simd

/// A photo that the splat can't learn from, and why.
public struct LeftOut: Sendable, Equatable
{
    public var photo: Int
    public var reason: Reason
}
