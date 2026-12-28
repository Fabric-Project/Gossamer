import Foundation
import Metal
import simd

extension PPISP
{
    /// Which part of a fisheye photo an image shows, if it does. Matches `Part` in PPISP.metal.
    struct Part
    {
        private var turn = matrix_identity_float3x3
        private var focal = SIMD2<Float>.one, center = SIMD2<Float>.zero, lensFocal = SIMD2<Float>.one, lensCenter = SIMD2<Float>.zero,
            distortion = SIMD2<Float>.zero, size = SIMD2<Float>.one
        private var isFisheye: UInt32 = 0

        init() {}
        /// `camera` is flat, and turned to `side`.
        init(_ camera: Camera, _ side: Panorama.Side, of lens: Fisheye)
        {
            turn = side.turn.transpose
            focal = camera.focal
            center = camera.center
            lensFocal = lens.focal
            lensCenter = lens.center
            distortion = [lens.distortion.k1, lens.distortion.k2]
            size = [Float(lens.width), Float(lens.height)]
            isFisheye = 1
        }
    }
}
