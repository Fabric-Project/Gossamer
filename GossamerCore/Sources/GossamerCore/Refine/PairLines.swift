import simd

/// Where matches between two photos should be if the camera moved like this, ready to be asked about each match
struct PairLines
{
    let essential: simd_double3x3
    let transposed: simd_double3x3
    /// What to scale positions by
    let scale: Double

    init(_ motion: PairMotion)
    {
        essential = motion.essential
        transposed = essential.transpose
        scale = motion.scale
    }
}
