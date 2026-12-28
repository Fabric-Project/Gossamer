import Foundation

/// What images.bin says about a photo.
struct ColmapPose
{
    var name: String
    var lensID: UInt32
    var rotation: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
    var translation: SIMD3<Float>

    /// COLMAP and benchmarks sort photos without their extensions.
    var sortingName: String { (name as NSString).deletingPathExtension }
}
