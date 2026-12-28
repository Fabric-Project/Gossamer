import CoreGraphics
import Foundation
import simd

/// A flat picture made from part of a panorama or fisheye photo.
struct Cut: Sendable, Equatable
{
    var side: Panorama.Side
    var width, height: Int
    var focal: Float
    var center: SIMD2<Float>
    /// Longest side of the largest picture from the same photo, so that all can be resized alike
    var largest: Int
    /// The lens as guessed, or nil for panoramas
    var fisheye: Fisheye?
}
