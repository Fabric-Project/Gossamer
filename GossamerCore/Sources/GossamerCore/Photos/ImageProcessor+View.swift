import CoreGraphics
import Metal
import simd

extension ImageProcessor
{
    enum View
    {
        /// Part of the upright photo, in its pixels.
        case crop(origin: SIMD2<Float>, size: SIMD2<Float>)
        /// What `ideal` would have seen, from a photo that `camera` took through a lens with `distortion`. Both have the photo's upright size.
        case corrected(camera: Camera, distortion: Distortion, ideal: Camera)
        /// A side of a panorama or of a photo taken with the fisheye `lens`, or part of it, with these focal lengths and center in the output's pixels.
        case side(Panorama.Side, focal: SIMD2<Float>, center: SIMD2<Float>, lens: Fisheye? = nil)
    }
}
