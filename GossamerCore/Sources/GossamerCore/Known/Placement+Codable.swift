import simd

extension Placement: Codable
{
    /// Scale, x, y, z and w of the rotation, and the translation
    public init(from decoder: Decoder) throws
    {
        let values = try [Double](from: decoder)
        guard values.count == 8, values[0] > 0 else
        {
            throw GossamerError.scene("the saved cameras are damaged")
        }
        self.init(
            scale: values[0], turn: simd_quatd(ix: values[1], iy: values[2], iz: values[3], r: values[4]).normalized,
            shift: SIMD3(values[5], values[6], values[7]))
    }

    public func encode(to encoder: Encoder) throws
    {
        try [scale, turn.imag.x, turn.imag.y, turn.imag.z, turn.real, shift.x, shift.y, shift.z].encode(to: encoder)
    }
}
