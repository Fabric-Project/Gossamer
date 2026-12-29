import simd

/// Sums over a patch of how its brightness changes across and down
struct PatchSlopes {
    var mean: Float = 0
    private var xx: Float = 0, xy: Float = 0, yy: Float = 0

    init() {}

    var determinant: Float { xx * yy - xy * xy }

    /// Brightness, and its slopes across and down
    @inline(__always) mutating func add(_ sample: SIMD3<Float>) {
        xx += sample.y * sample.y
        xy += sample.y * sample.z
        yy += sample.z * sample.z
        mean += sample.x
    }

    func solve(_ pull: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2(yy * pull.x - xy * pull.y, xx * pull.y - xy * pull.x) / determinant
    }
}
