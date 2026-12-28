/// COLMAP's numbers for lenses
enum ColmapLensModel: Int32, CaseIterable
{
    /// One focal length for both directions
    case simplePinhole = 0
    case pinhole = 1
    /// One focal length and k1, or also k2
    case simpleRadial = 2
    case radial = 3
    /// k1, k2, p1 and p2, or up to k6
    case openCV = 4
    case fullOpenCV = 6
}
