import AVFoundation
import Metal
import Synchronization

extension Movie
{
    /// What a movie says about the camera and lens that took it, and the focal length that would show as much on a full-frame camera, or 0.
    struct Tags { var names: [String: String] = [:], focal35 = 0.0 }
}
