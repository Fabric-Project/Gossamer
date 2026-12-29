import Foundation
import Metal
import simd

extension Reconstruction
{
    public struct Shot: Sendable
    {
        /// Index of the photo.
        public var photo: Int
        /// In pixels of the full upright photo. The lens bends light by `distortion` on top.
        public var camera: Camera
        public var distortion: Distortion
        /// The lens that took the whole photo, if this is a flat part of a fisheye photo. `distortion` is none then.
        public var fisheye: Fisheye?
        /// What to multiply the photo's light by to match the exposure and white balance of the others.
        public var gain = SIMD3<Float>.one
        /// How many points hold the photo in place. For movies, how many matches with the others.
        public var support = 0
        /// Whether what the photo shows agrees with a camera that came from a file. Nil if nothing told.
        var fits: Bool?

        /// The camera that takes the photo without distortion
        var straightCamera: Camera { distortion == Distortion() ? camera : distortion.corrected(camera) }
    }
}
