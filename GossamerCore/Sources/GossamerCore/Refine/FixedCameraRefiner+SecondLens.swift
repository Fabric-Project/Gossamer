import simd

extension FixedCameraRefiner
{
    /// Another lens of a phone whose first lens takes part in `refine`
    struct SecondLens
    {
        /// Which camera the first lens is
        let first: Int
        let offset: LensOffset
        /// With the focal length that the phone says it has. Where it is doesn't matter.
        let camera: Camera
        /// Per moment. Those that weren't looked at are empty.
        let features: [Features]
    }
}
