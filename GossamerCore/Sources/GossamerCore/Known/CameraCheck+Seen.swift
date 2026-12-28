import simd

extension CameraCheck
{
    /// The details of one photo, and where they would be without the lens's distortion
    struct Seen
    {
        let camera: Camera
        let features: Features
        let positions: [SIMD2<Float>]

        init(_ shot: Reconstruction.Shot, size: (width: Int, height: Int), _ features: Features)
        {
            let camera = shot.camera.resized(width: size.width, height: size.height)
            let bend = shot.distortion
            self.camera = camera
            self.features = features
            positions = features.positions.map { bend.undo(($0 - camera.center) / camera.focal) * camera.focal + camera.center }
        }
    }
}
