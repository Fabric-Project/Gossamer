import Dispatch
import Foundation
import Metal
import simd

/// A photo to learn from, with the camera that took it. Both have the same size, and the photo no lens distortion.
struct TrainingPhoto: Sendable
{
    /// Nil if it is `stored`
    var image: PixelImage?
    var camera: Camera
    /// Photos of the same lens have the same number.
    var lens = 0
    /// Photos of the same clock have the same number, counted from 0. Nil if their times are exact, or don't matter.
    var clock: Int?
    /// In stops, compared with the other photos. 0 if unknown.
    var exposure: Float = 0
    /// What to multiply its light by to match the other photos, as far as known.
    var gain = SIMD3<Float>.one
    /// Parts of one photo have the same number, counted from 0. Nil if all are whole.
    var source: Int?
    /// Photos with the same number keep their places to each other if `TrainingOptions.adjustsCameras`, such as the frames of a movie. Nil if each photo, or all
    /// parts of one, may move on their own.
    var pose: Int?
    /// Which part it is, if that photo was taken with a fisheye lens
    var fisheye: (side: Panorama.Side, lens: Fisheye)?
    /// At 1/1, 1/2 and 1/4 size, if there are too many photos to keep in memory
    var stored: [StoredPicture] = []
}
