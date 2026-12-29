import Foundation
import Metal
import simd

extension CameraRefiner
{
    /// A photo to find the camera of.
    struct Shot: Sendable
    {
        var url: URL
        /// An approximate camera, if there is one.
        var start: Camera?
        /// Size, and a guess of the focal length for photos whose lens has no approximate camera.
        var guess: Camera
        /// Photos with equal numbers share a lens.
        var lens = 0
        /// Photos with equal numbers were taken at the same time and place, each turned from the rig by `turn`. Nil if on its own. The lens of
        /// a rig's photos is exactly that of `guess`.
        var rig: Int?
        var turn = matrix_identity_float3x3
        /// If the rig is a fisheye photo, a guess of its lens, for the photo at the scale of `guess`. The same for all of a rig and lens.
        var fisheye: Fisheye?
        /// What the phone's sensors say, if one filmed it
        var sensed: Sensed?
    }
}
