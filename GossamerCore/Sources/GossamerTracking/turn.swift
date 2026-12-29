import simd

/// Rotation by the vector's length around its direction.
public func turn(_ v: SIMD3<Double>) -> simd_double3x3
{
    let angle = simd_length(v)
    return angle > 1e-300 ? simd_double3x3(simd_quatd(angle: angle, axis: v / angle)) : matrix_identity_double3x3
}
