import Foundation
import Metal
import simd

/// Points in a photo that can be found again in other photos, at sub-pixel precision (SIFT, Lowe 2004), with
/// square-rooted descriptors (Arandjelovic and Zisserman, 2012). `FeatureFinder` finds them.
struct Features: Sendable
{
    static let descriptorSize = 128

    /// In pixels of the photo, where pixel centers sit at +0.5.
    var positions: [SIMD2<Float>] = []
    var scales: [Float] = []
    var colors: [SIMD3<UInt8>] = []
    /// 128 bytes per feature, 512 times a unit vector.
    var descriptors: [UInt8] = []

    var count: Int { positions.count }
}
