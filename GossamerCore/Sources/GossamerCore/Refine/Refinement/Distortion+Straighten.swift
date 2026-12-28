import simd

extension Distortion
{
    /// Where a photo by `camera` would show what is at `position` if its lens didn't distort.
    func straightened(_ position: SIMD2<Float>, _ camera: Camera) -> SIMD2<Float>
    {
        undo((position - camera.center) / camera.focal) * camera.focal + camera.center
    }
}
