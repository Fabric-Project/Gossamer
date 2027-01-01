import simd

/// Where another lens of a phone is, seen from the first one, as the phone says
struct LensOffset
{
    /// From the axes of the first lens's upright pictures to those of this one's
    let turn: simd_double3x3
    /// In meters, along the axes of this lens
    let shift: SIMD3<Double>

    init(turn: simd_double3x3, shift: SIMD3<Double>)
    {
        self.turn = turn
        self.shift = shift
    }

    /// `fromFirst` is as in `CaptureInfo.Lens`. Stored pictures have to be turned a quarter clockwise `quarterTurns` times to be upright.
    init?(fromFirst m: [Float]?, quarterTurns: Int)
    {
        guard let m = m?.map({ Double($0) }), m.count == 12 else
        {
            return nil
        }
        let quarter = simd_double3x3(rows: [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        let upright = (0..<quarterTurns).reduce(matrix_identity_double3x3) { turned, _ in quarter * turned }
        let own = simd_double3x3(rows: [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]])
        turn = upright * own * upright.transpose
        shift = upright * SIMD3(m[3], m[7], m[11]) / 1000
    }
}
