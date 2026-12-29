import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    /// How well matches fit cameras, and the floor
    struct Views
    {
        let pairs: [(Int, Int)]
        /// Where features are, per moment and camera
        let pixels: [[[SIMD2<Double>]]]

        /// Takes over what `known` lenses saw where that is the same, for most changes only move or turn a camera.
        func sight(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], known: (lenses: [Lens], sight: Sight)? = nil) -> Sight
        {
            Sight(
                a: Self.known(known?.lenses[pair.0], lenses[pair.0], known?.sight.a)
                    ?? lenses[pair.0].rays(matches.map { pixels[$0.moment][pair.0][$0.a] }),
                b: Self.known(known?.lenses[pair.1], lenses[pair.1], known?.sight.b)
                    ?? lenses[pair.1].rays(matches.map { pixels[$0.moment][pair.1][$0.b] }))
        }

        private static func known(_ old: Lens?, _ new: Lens, _ rays: [SIMD3<Double>]?) -> [SIMD3<Double>]?
        {
            guard let old, old.focal == new.focal, old.center == new.center, old.bend == new.bend else
            {
                return nil
            }
            return rays
        }

        /// Distance in pixels between a match and the nearest one that these cameras allow (Sampson's approximation).
        func errors(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], _ sight: Sight? = nil) -> [Double]
        {
            let sight = sight ?? self.sight(lenses, pair, matches)
            let (a, b) = (lenses[pair.0], lenses[pair.1])
            let e = a.essential(to: b)
            let back = e.transpose
            return matches.indices.map { i in
                let p = sight.a[i]
                let q = sight.b[i]
                let l = e * p
                let k = back * q
                let u = SIMD2(l.x, l.y) / b.focal
                let v = SIMD2(k.x, k.y) / a.focal
                return simd_dot(q, l) / max(simd_length_squared(u) + simd_length_squared(v), 1e-30).squareRoot()
            }
        }

        /// Distance in pixels between each match and where it would be if it were on the floor.
        func overFloor(_ lenses: [Lens], _ pair: (Int, Int), _ matches: [Match], _ plane: SIMD3<Double>, _ sight: Sight? = nil)
            -> [Double]
        {
            let sight = sight ?? self.sight(lenses, pair, matches)
            let (a, b) = (lenses[pair.0], lenses[pair.1])
            let turn = a.rotation.transpose
            let height = 1 - simd_dot(plane, a.position)
            return matches.indices.map { i in
                let d = turn * sight.a[i]
                let q = sight.b[i]
                let toward = simd_dot(plane, d)
                guard height * toward > 1e-9 else
                {
                    return 1e4
                }
                let there = b.rotation * (a.position + d * (height / toward) - b.position)
                guard there.z > 1e-6 else
                {
                    return 1e4
                }
                return simd_length((SIMD2(there.x, there.y) / there.z - SIMD2(q.x, q.y)) * b.focal)
            }
        }

        func onFloor(_ lenses: [Lens], _ matches: [[Match]], _ plane: SIMD3<Double>, within: Double) -> [[Bool]]
        {
            zip(pairs, matches).map { pair, list in zip(list, overFloor(lenses, pair, list, plane)).map { $0.moment == 0 && $1 < within } }
        }

        /// The plane that holds the most points, as the vector n for which n x = 1 on it. Nil if less than a third are on it.
        func floor(_ lenses: [Lens], _ matches: [[Match]]) -> SIMD3<Double>?
        {
            let points = zip(pairs, matches).flatMap { pair, list in list.map { point(lenses, pair, $0) } }
            var random = SeededRandom(state: 0)
            var best = (count: 0, plane: SIMD3<Double>.zero)
            for _ in 0..<2000
            {
                let m = simd_double3x3(rows: (0..<3).map { _ in points.randomElement(using: &random)! })
                guard abs(m.determinant) > 1e-9 else
                {
                    continue
                }
                let n = m.inverse * SIMD3(1, 1, 1)
                let limit = 0.015 * simd_length(n)
                let count = points.count { abs(simd_dot($0, n) - 1) < limit }
                if count > best.count
                {
                    best = (count, n)
                }
            }
            return best.count * 3 > points.count ? best.plane : nil
        }

        private func point(_ lenses: [Lens], _ pair: (Int, Int), _ match: Match) -> SIMD3<Double>
        {
            let (a, b) = (lenses[pair.0], lenses[pair.1])
            return a.meet(b, a.ray(pixels[match.moment][pair.0][match.a]), b.ray(pixels[match.moment][pair.1][match.b]))
        }
    }
}
