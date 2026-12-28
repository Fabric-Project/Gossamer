import Foundation
import simd

/// Scale, then rotation, then translation, like `Similarity`, but precise enough for maps. Moves the space of another tool into ours, which
/// is upright and so large that the scene is about 5 away from the cameras.
public struct Placement: Sendable, Equatable
{
    public var scale = 1.0
    public var turn = simd_quatd(real: 1, imag: .zero)
    public var shift = SIMD3<Double>.zero

    public init(scale: Double = 1, turn: simd_quatd = simd_quatd(real: 1, imag: .zero), shift: SIMD3<Double> = .zero)
    {
        self.scale = scale
        self.turn = turn
        self.shift = shift
    }

    var inverse: Placement
    {
        Placement(scale: 1 / scale, turn: turn.inverse, shift: -turn.inverse.act(shift) / scale)
    }

    func applied(to point: SIMD3<Double>) -> SIMD3<Double>
    {
        scale * turn.act(point) + shift
    }

    /// The camera that sees the moved world as the original one saw the world
    func applied(rotation: simd_double3x3, translation: SIMD3<Double>) -> (rotation: simd_double3x3, translation: SIMD3<Double>)
    {
        let moved = rotation * simd_double3x3(turn).transpose
        return (moved, scale * translation - moved * shift)
    }

    /// First this, then a larger or smaller scale
    func scaled(by factor: Double) -> Placement
    {
        Placement(scale: scale * factor, turn: turn, shift: shift * factor)
    }
}
