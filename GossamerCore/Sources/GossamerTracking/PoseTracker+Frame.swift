import Foundation
import simd

extension PoseTracker
{
    /// What the wide camera saw
    public struct Frame: Sendable
    {
        public var seconds: Double
        public var picture: GrayPicture
        /// In pixels of `picture`
        public var focal, center: SIMD2<Float>
        /// From directions in which z is up to the camera's, as the gyroscope knows
        public var turn: simd_float3x3

        public init(seconds: Double, picture: GrayPicture, focal: SIMD2<Float>, center: SIMD2<Float>, turn: simd_float3x3)
        {
            self.seconds = seconds
            self.picture = picture
            self.focal = focal
            self.center = center
            self.turn = turn
        }
    }
}
