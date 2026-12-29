import Foundation
import simd

extension PoseTracker
{
    public struct Pose: Sendable, Equatable
    {
        /// From the world, in which z is up, to the camera
        public var turn: simd_float3x3
        /// Where the camera is
        public var place: SIMD3<Float>
        /// How far away most of what it sees is
        public var distance: Float
        /// How many corners agree. Few mean that the place is a guess.
        public var support: Int
        /// Goes up when the phone lost its way. Places are only comparable where this is equal.
        public var stretch: Int
    }
}
