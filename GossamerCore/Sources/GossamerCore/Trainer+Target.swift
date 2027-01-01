import Dispatch
import Foundation
import Metal
import simd

extension Trainer
{
    struct Target
    {
        var photo, lens: Int
        var exposure: Float
        var camera: Camera
        var pixels: TargetPixels
        var part = PPISP.Part()
        /// Which of `CameraPoses` it goes by
        var pose: Int?
        /// See `TrainingPhoto.clock`.
        var clock: Int?

        /// The same with its pixels in memory
        func loaded() throws -> Target
        {
            var target = self
            target.pixels = .memory(try pixels.buffer())
            return target
        }
    }
}
