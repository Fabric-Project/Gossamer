import Foundation
import Metal
import simd

extension MovingScene
{
    /// `time` is when a point was there, in seconds since the first frame, or nil for what never moves.
    public struct Point: Sendable
    {
        public var position: SIMD3<Float>, color: SIMD3<UInt8>, time: Float?
        public init(position: SIMD3<Float>, color: SIMD3<UInt8>, time: Float?)
        {
            self.position = position
            self.color = color
            self.time = time
        }
    }
}
