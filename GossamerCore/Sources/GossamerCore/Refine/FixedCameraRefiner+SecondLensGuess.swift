import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// A second lens, and what numbers change about where the phone says it is
    struct SecondLensGuess: CustomStringConvertible
    {
        /// How far off the phone may be: its turn (3), for lenses float to keep pictures steady; the focal length, as it changes with the distance in
        /// focus; the bend (2); and how long a meter is.
        private static let doubts = [0.01, 0.01, 0.01, 0.02, 0.1, 0.1, 0.2]
        /// How long a meter usually is, if the farthest two cameras are 1 apart. Two lenses are 2 cm apart, which says little about it, and matters as little.
        private static let usualMeter = 0.4

        private let first: Lens, offset: LensOffset
        private let focal: SIMD2<Double>, center: SIMD2<Double>
        private var x = [Double](repeating: 0, count: doubts.count - 1) + [usualMeter]

        init(first: Lens, offset: LensOffset, camera: Camera)
        {
            self.first = first
            self.offset = offset
            focal = SIMD2(camera.focal)
            center = SIMD2(camera.center)
        }

        var lens: Lens { lens(x) }

        var description: String
        {
            String(
                format: "turned by %.2f° from where the phone says, focal x%.3f, distortion %.4f %.4f, a meter is %.3f",
                simd_length(SIMD3(x[0], x[1], x[2])) * 180 / .pi, exp(x[3]), x[4], x[5], x[6])
        }

        private func lens(_ x: [Double]) -> Lens
        {
            let rotation = turn(SIMD3(x[0], x[1], x[2])) * offset.turn * first.rotation
            return Lens(
                rotation: rotation, position: first.position - rotation.transpose * offset.shift * x[6], focal: focal * exp(x[3]), center: center,
                bend: SIMD2(x[4], x[5]))
        }

        /// A few steps of least squares over where things are and where this lens sees them. Errors from `scale` pixels on are doubted.
        mutating func improve(_ places: [(position: SIMD3<Double>, pixel: SIMD2<Double>)], scale: Double)
        {
            for _ in 0..<6
            {
                guard let change = step(places, scale) else
                {
                    return
                }
                x = zip(x, change).map { $0 + $1 }
            }
        }

        private func step(_ places: [(position: SIMD3<Double>, pixel: SIMD2<Double>)], _ scale: Double) -> [Double]?
        {
            let nudge = 1e-6
            let now = lens(x)
            let nudged = x.indices.map { k -> Lens in
                var other = x
                other[k] += nudge
                return lens(other)
            }
            var equations = NormalEquations(x.count)
            for (position, pixel) in places
            {
                guard let at = now.project(position) else
                {
                    continue
                }
                let error = (at - pixel) / scale
                let slopes = nudged.map { (($0.project(position) ?? at) - at) / (nudge * scale) }
                let weight = 1 / (1 + simd_length_squared(error))
                equations.add(slopes.map(\.x), error.x, weight: weight)
                equations.add(slopes.map(\.y), error.y, weight: weight)
            }
            for (k, doubt) in Self.doubts.enumerated()
            {
                equations.hold(k, spread: doubt, offset: x[k] - (k == x.count - 1 ? Self.usualMeter : 0))
            }
            return equations.solved()
        }
    }
}
