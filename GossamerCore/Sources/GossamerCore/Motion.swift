import Foundation
import Metal
import simd

/// How a splat moves and when it shows. The GPU reads and writes the same 5 tightly packed floats, in this order.
public struct Motion: Equatable, Sendable
{
    public static let floatCount = 5
    /// Never moves or fades.
    public static let still = Motion(velocity: .zero, time: 0, logDuration: 100)

    /// World units per second.
    public var velocity: SIMD3<Float>
    /// Seconds into the clip at which the splat is at its position and shows most.
    public var time: Float
    /// Log of the standard deviation, in seconds, of the Gaussian by which it fades around `time`.
    public var logDuration: Float

    public init(velocity: SIMD3<Float>, time: Float, logDuration: Float)
    {
        self.velocity = velocity
        self.time = time
        self.logDuration = logDuration
    }
    init(at p: UnsafePointer<Float>)
    {
        self.init(velocity: [p[0], p[1], p[2]], time: p[3], logDuration: p[4])
    }

    public var isStill: Bool { logDuration > 5 }
    var floats: [Float] { [velocity.x, velocity.y, velocity.z, time, logDuration] }
}
