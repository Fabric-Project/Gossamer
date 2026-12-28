import Foundation
import simd

/// The matches between two photos, as directions from their cameras.
struct PairMatches
{
    /// How far off the start may be: a few degrees, a good part of the direction of travel, and a few percent of the focal length
    private static let doubts = [0.05, 0.05, 0.05, 0.3, 0.3, 0.03]

    private let first: [SIMD2<Double>]
    private let second: [SIMD2<Double>]
    /// Pixels per unit
    private let focal: Double

    init(_ a: [SIMD2<Float>], _ b: [SIMD2<Float>], from: Camera, to: Camera)
    {
        let fromFocal = SIMD2<Double>(from.focal)
        let toFocal = SIMD2<Double>(to.focal)
        first = a.map { SIMD2<Double>($0 - from.center) / fromFocal }
        second = b.map { SIMD2<Double>($0 - to.center) / toFocal }
        focal = (fromFocal.x + toFocal.x) / 2
    }

    var indices: Range<Int> { first.indices }

    /// Distance in pixels to the line where the match should be (Sampson's approximation).
    func error(_ essential: simd_double3x3, _ scale: Double, _ match: Int) -> Double
    {
        let x = SIMD3(first[match] * scale, 1)
        let y = SIMD3(second[match] * scale, 1)
        let l = essential * x
        let m = essential.transpose * y
        return simd_dot(y, l) / max(l.x * l.x + l.y * l.y + m.x * m.x + m.y * m.y, 1e-30).squareRoot() * focal
    }

    /// The motion after one step of least squares over matches up to twice `distance` from their lines. Nil if they can't tell.
    func improve(_ motion: PairMotion, within distance: Double) -> PairMotion?
    {
        let nudge = 1e-6
        let nudged = (0..<6).map { unknown -> (essential: simd_double3x3, scale: Double) in
            var change = [Double](repeating: 0, count: 6)
            change[unknown] = nudge
            let moved = motion.moved(by: change)
            return (moved.essential, moved.scale)
        }
        let essential = motion.essential
        let scale = motion.scale
        var equations = NormalEquations(6)
        var derivatives = [Double](repeating: 0, count: 6)
        for match in indices
        {
            let error = error(essential, scale, match)
            guard abs(error) < 2 * distance else
            {
                continue
            }
            for unknown in 0..<6
            {
                derivatives[unknown] = (self.error(nudged[unknown].essential, nudged[unknown].scale, match) - error) / nudge
            }
            equations.add(derivatives, error, weight: 1 / (1 + error * error / (distance * distance / 4)))
        }
        for unknown in 0..<6
        {
            equations.hold(unknown, spread: Self.doubts[unknown], offset: unknown == 5 ? motion.zoom : 0)
        }
        return equations.solved().map(motion.moved)
    }
}
