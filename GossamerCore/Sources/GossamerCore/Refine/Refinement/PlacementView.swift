import simd

/// Known points that a photo to be placed seems to show.
struct PlacementView
{
    var photo: Int
    var points: [SIMD3<Float>] = []
    /// Per point, where the photo shows it
    var positions: [SIMD2<Float>] = []
    /// Per point, which feature of the photo it is. Several points may match the same one.
    var details: [Int] = []
}
