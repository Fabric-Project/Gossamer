import simd

/// Eight `PairLines`, which answer for a match all at once. For least squares, that is where the match should be, and where it would be after a small
/// change of each unknown.
struct PairLineBundle
{
    /// Per column and row of the essential matrices, one lane for each
    private var xx = SIMD8<Double>.zero, xy = SIMD8<Double>.zero, xz = SIMD8<Double>.zero
    private var yx = SIMD8<Double>.zero, yy = SIMD8<Double>.zero, yz = SIMD8<Double>.zero
    private var zx = SIMD8<Double>.zero, zy = SIMD8<Double>.zero, zz = SIMD8<Double>.zero
    private var scale = SIMD8<Double>.zero

    @inline(__always)
    init(_ lines: (Int) -> PairLines)
    {
        for lane in 0..<SIMD8<Double>.scalarCount
        {
            let own = lines(lane)
            (xx[lane], xy[lane], xz[lane]) = (own.essential.columns.0.x, own.essential.columns.0.y, own.essential.columns.0.z)
            (yx[lane], yy[lane], yz[lane]) = (own.essential.columns.1.x, own.essential.columns.1.y, own.essential.columns.1.z)
            (zx[lane], zy[lane], zz[lane]) = (own.essential.columns.2.x, own.essential.columns.2.y, own.essential.columns.2.z)
            scale[lane] = own.scale
        }
    }

    /// The same as `PairMatches.error` for each of the lines, to the last bit
    @inline(__always)
    func errors(_ first: SIMD2<Double>, _ second: SIMD2<Double>, focal: Double) -> SIMD8<Double>
    {
        let x = first.x * scale
        let y = first.y * scale
        let u = second.x * scale
        let v = second.y * scale
        // Added up in the order in which simd multiplies matrices
        let lineX = zx + simd_muladd(yx, y, xx * x)
        let lineY = zy + simd_muladd(yy, y, xy * x)
        let lineZ = zz + simd_muladd(yz, y, xz * x)
        let backX = xz + simd_muladd(xy, v, xx * u)
        let backY = yz + simd_muladd(yy, v, yx * u)
        let distance = u * lineX + v * lineY + lineZ
        let lengths = lineX * lineX + lineY * lineY + backX * backX + backY * backY
        return distance / simd_max(lengths, SIMD8(repeating: 1e-30)).squareRoot() * (focal / scale)
    }
}
