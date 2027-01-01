import simd

extension FixedCameraRefiner
{
    /// A detail whose place is known, for two cameras agree on it
    struct KnownPoint
    {
        let moment: Int
        let position: SIMD3<Double>
        /// The two cameras, and which of their features it is
        let views: [(camera: Int, feature: Int)]
    }
}
