import simd

extension KnownCameras
{
    /// One photo's camera, in the folder's own space
    public struct Shot: Sendable
    {
        /// The photo's name, maybe with folders
        public let name: String
        /// From the world to the camera
        let rotation: simd_double3x3
        let translation: SIMD3<Double>
        let lens: KnownLens
        /// How many points it sees, and how far off those are in pixels at the middle. Nil if the folder doesn't tell.
        let seen: Int
        let error: Double?

        var position: SIMD3<Double> { -(rotation.transpose * translation) }
    }
}
