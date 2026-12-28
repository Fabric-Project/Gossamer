import Foundation
import Metal
import simd

/// One trainable Gaussian. The GPU reads and writes the same 14 tightly packed floats, in this order.
public struct Splat: Equatable, Sendable
{
    public static let floatCount = 14

    init(floats f: [Float])
    {
        self.init(
            position: [f[0], f[1], f[2]], logScale: [f[3], f[4], f[5]], rotation: [f[6], f[7], f[8], f[9]],
            opacityLogit: f[10], dc: [f[11], f[12], f[13]])
    }

    public var position: SIMD3<Float>
    public var logScale: SIMD3<Float>
    /// Quaternion as w, x, y, z. Need not be normalized.
    public var rotation: SIMD4<Float>
    public var opacityLogit: Float
    /// Degree-0 spherical harmonic coefficients.
    public var dc: SIMD3<Float>

    public init(
        position: SIMD3<Float>, logScale: SIMD3<Float>, rotation: SIMD4<Float>,
        opacityLogit: Float, dc: SIMD3<Float>
    )
    {
        self.position = position
        self.logScale = logScale
        self.rotation = rotation
        self.opacityLogit = opacityLogit
        self.dc = dc
    }

    init(at p: UnsafePointer<Float>)
    {
        self.init(
            position: [p[0], p[1], p[2]], logScale: [p[3], p[4], p[5]], rotation: [p[6], p[7], p[8], p[9]],
            opacityLogit: p[10], dc: [p[11], p[12], p[13]])
    }

    func write(to p: UnsafeMutablePointer<Float>)
    {
        for k in 0..<3
        {
            p[k] = position[k]
            p[3 + k] = logScale[k]
            p[11 + k] = dc[k]
        }
        for k in 0..<4
        {
            p[6 + k] = rotation[k]
        }
        p[10] = opacityLogit
    }

    /// Unit vectors of the splat's own axes, as columns.
    var axes: simd_float3x3 { simd_float3x3(simd_quatf(ix: rotation.y, iy: rotation.z, iz: rotation.w, r: rotation.x).normalized) }

    public var floats: [Float]
    {
        [
            position.x, position.y, position.z, logScale.x, logScale.y, logScale.z,
            rotation.x, rotation.y, rotation.z, rotation.w, opacityLogit, dc.x, dc.y, dc.z
        ]
    }
}
