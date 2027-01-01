import Foundation
import simd

/// The matches between two photos, as directions from their cameras.
struct PairMatches
{
    /// How far off the start may be: a few degrees, a good part of the direction of travel, and a few percent of the focal length
    private static let doubts = SIMD8(0.05, 0.05, 0.05, 0.3, 0.3, 0.03, 0, 0)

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

    /// Distance in pixels to the line where the match should be (Sampson's approximation). A longer focal length brings directions closer together, but the
    /// distance stays one in the photo. Else zooming in would make every error smaller.
    func error(_ lines: PairLines, _ match: Int) -> Double
    {
        let x = SIMD3(first[match] * lines.scale, 1)
        let y = SIMD3(second[match] * lines.scale, 1)
        let l = lines.essential * x
        let m = lines.transposed * y
        return simd_dot(y, l) / max(l.x * l.x + l.y * l.y + m.x * m.x + m.y * m.y, 1e-30).squareRoot() * (focal / lines.scale)
    }

    /// The same for eight lines at once
    @inline(__always)
    func errors(_ bundle: PairLineBundle, _ match: Int) -> SIMD8<Double>
    {
        bundle.errors(first[match], second[match], focal: focal)
    }

    /// The motion after one step of least squares over matches up to twice `distance` from their lines. Nil if they can't tell.
    func improve(_ motion: PairMotion, within distance: Double) -> PairMotion?
    {
        let nudge = 1e-6
        let unchanged = PairLines(motion)
        let bundle = PairLineBundle { unknown in
            guard unknown < 6 else
            {
                return unchanged
            }
            var change = SIMD8<Double>.zero
            change[unknown] = nudge
            return PairLines(motion.moved(by: change))
        }
        var equations = SixEquations()
        for match in indices
        {
            let errors = errors(bundle, match)
            let error = errors[6]
            guard abs(error) < 2 * distance else
            {
                continue
            }
            // Nothing for the last 2, which did not change
            let derivatives = (errors - error) / nudge
            equations.add(derivatives, error, weight: 1 / (1 + error * error / (distance * distance / 4)))
        }
        for unknown in 0..<6
        {
            equations.hold(unknown, spread: Self.doubts[unknown], offset: unknown == 5 ? motion.zoom : 0)
        }
        return equations.solved().map(motion.moved)
    }
}
