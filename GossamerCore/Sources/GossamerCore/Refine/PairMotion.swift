import Foundation
import GossamerTracking
import simd

/// How the second camera of a pair moved from the first. Its length can't be seen, so it is only a direction.
struct PairMotion
{
    var rotation: simd_double3x3
    var travel: SIMD3<Double>
    /// Logarithm of the correction to the focal length
    var zoom = 0.0

    /// Nil if both cameras are at the same place.
    init?(from: Camera, to: Camera)
    {
        let rotation = to.matrix * from.matrix.transpose
        let travel = SIMD3<Double>(to.translation) - rotation * SIMD3<Double>(from.translation)
        guard simd_length(travel) > 1e-9 else
        {
            return nil
        }
        self.rotation = rotation
        self.travel = simd_normalize(travel)
    }

    var essential: simd_double3x3
    {
        simd_double3x3(columns: (simd_cross(travel, rotation[0]), simd_cross(travel, rotation[1]), simd_cross(travel, rotation[2])))
    }

    /// What to scale positions by
    var scale: Double { exp(-zoom) }

    /// Changed by a turn (3 values), two steps across the direction of travel, and a zoom. The last 2 values mean nothing.
    func moved(by change: SIMD8<Double>) -> PairMotion
    {
        let side = simd_normalize(simd_cross(travel, abs(travel.x) < 0.8 ? [1, 0, 0] : [0, 1, 0]))
        let up = simd_cross(travel, side)
        var next = self
        next.rotation = turn(SIMD3(change[0], change[1], change[2])) * rotation
        next.travel = simd_normalize(travel + change[3] * side + change[4] * up)
        next.zoom = zoom + change[5]
        return next
    }
}
