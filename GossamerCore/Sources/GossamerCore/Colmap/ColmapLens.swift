/// What cameras.bin says about a camera, as far as InstantGS uses it.
struct ColmapLens
{
    /// In pixels of an image of `size`
    var focal: SIMD2<Double>
    var size: SIMD2<Double>
}
