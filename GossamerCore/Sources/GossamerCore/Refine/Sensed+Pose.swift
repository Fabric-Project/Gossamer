import Foundation
import simd

extension Sensed
{
    struct Pose: Sendable
    {
        /// The camera at the size of the photo
        var camera: Camera
        /// How far away most of what it sees is
        var distance: Float
        /// How many of its units make a meter, or 0 if LiDAR didn't tell
        var perMeter: Float
        /// Only cameras for which this is equal count from the same place: those of one stretch of one movie, or what `TakeAlignment` put together.
        var way: Int
    }
}
