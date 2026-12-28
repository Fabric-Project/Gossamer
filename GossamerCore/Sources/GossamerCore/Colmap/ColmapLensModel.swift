/// COLMAP's numbers for lenses without distortion
enum ColmapLensModel: Int32
{
    /// One focal length for both directions
    case simplePinhole = 0
    case pinhole = 1
}
